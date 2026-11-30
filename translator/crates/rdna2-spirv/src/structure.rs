//! Arranges a control-flow graph as nested loops and conditionals driven by a block-number variable: a port of
//! `tools/cfg_structure.py`.
//!
//! `succ[b]` lists the blocks block `b` can go to next (none: the program ends there); block 0 is the entry. Every
//! block ends by storing its successor's number in `%pc`. The tree says where each block's code goes:
//!
//! - [`Item::Block`]: run the block;
//! - [`Item::Guard`]: if `%pc` names the block, run the items (they start with that block or its loop);
//! - [`Item::Loop`]: repeat the items, which start with the header, for as long as `%pc` names the header after.
//!
//! Each natural loop becomes a loop item; inside a loop (and at the top level) members nest by dominance behind
//! guards, so a jump falls out of the guards it is in to the level where a later guard matches.

use std::collections::{BTreeSet, HashMap};

/// One entry of a structured tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Item {
    /// Run this block.
    Block(usize),
    /// Run the items when `%pc` names this block.
    Guard(usize, Vec<Item>),
    /// Repeat the items while `%pc` names this header afterwards.
    Loop(usize, Vec<Item>),
}

/// Reverse postorder from block 0, the retreating edges of that walk, and each block's predecessors (`_order`).
/// Reverse postorder, retreating edges, predecessors.
type Order = (Vec<usize>, Vec<(usize, usize)>, HashMap<usize, Vec<usize>>);

fn order(succ: &[Vec<usize>]) -> Order {
    let mut state = vec![0u8; succ.len()];
    let (mut post, mut back) = (Vec::new(), Vec::new());
    state[0] = 1;
    let mut stack = vec![(0usize, 0usize)];
    while let Some(&mut (v, ref mut at)) = stack.last_mut() {
        let mut pushed = None;
        while *at < succ[v].len() {
            let w = succ[v][*at];
            *at += 1;
            if state[w] == 0 {
                state[w] = 1;
                pushed = Some(w);
                break;
            }
            if state[w] == 1 {
                back.push((v, w));
            }
        }
        match pushed {
            Some(w) => stack.push((w, 0)),
            None => {
                state[v] = 2;
                post.push(v);
                stack.pop();
            }
        }
    }
    post.reverse();
    let mut preds: HashMap<usize, Vec<usize>> = HashMap::new();
    for &v in &post {
        for &w in &succ[v] {
            preds.entry(w).or_default().push(v);
        }
    }
    (post, back, preds)
}

/// Immediate dominators (Cooper, Harvey and Kennedy) and RPO positions (`_dominators`).
fn dominators(
    rpo: &[usize],
    preds: &HashMap<usize, Vec<usize>>,
) -> (HashMap<usize, usize>, HashMap<usize, usize>) {
    let pos: HashMap<usize, usize> = rpo.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let mut idom = HashMap::from([(rpo[0], rpo[0])]);
    let mut changed = true;
    while changed {
        changed = false;
        for &v in &rpo[1..] {
            let mut new: Option<usize> = None;
            for &p in preds.get(&v).map_or(&[][..], Vec::as_slice) {
                if !idom.contains_key(&p) {
                    continue;
                }
                let Some(n) = new else {
                    new = Some(p);
                    continue;
                };
                let (mut a, mut b) = (p, n);
                while a != b {
                    while pos[&a] > pos[&b] {
                        a = idom[&a];
                    }
                    while pos[&b] > pos[&a] {
                        b = idom[&b];
                    }
                }
                new = Some(a);
            }
            if let Some(n) = new {
                if idom.get(&v) != Some(&n) {
                    idom.insert(v, n);
                    changed = true;
                }
            }
        }
    }
    (idom, pos)
}

fn dominates(
    idom: &HashMap<usize, usize>,
    pos: &HashMap<usize, usize>,
    a: usize,
    mut b: usize,
) -> bool {
    while pos[&b] > pos[&a] {
        b = idom[&b];
    }
    a == b
}

/// A member of a region: a block, or a loop named by its header.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Member {
    B(usize),
    L(usize),
}

impl Member {
    fn block(self) -> usize {
        match self {
            Member::B(x) | Member::L(x) => x,
        }
    }
}

/// An item while the tree is built, with its nested list as an index into the arena.
enum Raw {
    Block(usize),
    Guard(usize, usize),
    Loop(usize, usize),
}

enum Task {
    Emit {
        out: usize,
        parent: Option<usize>,
        m: Member,
        depth: usize,
    },
    OpenGuard {
        parent: usize,
        m: Member,
        depth: usize,
    },
}

const MAX_GUARD_DEPTH: usize = 16;

/// The structured tree of `succ`, or `None` when the graph is irreducible (`structure`).
pub fn structure(succ: &[Vec<usize>]) -> Option<Vec<Item>> {
    let (rpo, back, preds) = order(succ);
    let (idom, pos) = dominators(&rpo, &preds);
    if !back.iter().all(|&(v, w)| dominates(&idom, &pos, w, v)) {
        return None;
    }
    // Natural loops in the order their back edges were found, and the innermost loop of each block.
    let mut heads: Vec<usize> = Vec::new();
    let mut bodies: HashMap<usize, BTreeSet<usize>> = HashMap::new();
    for &(v, h) in &back {
        if !bodies.contains_key(&h) {
            heads.push(h);
        }
        let body = bodies.entry(h).or_insert_with(|| BTreeSet::from([h]));
        let mut work = vec![v];
        while let Some(x) = work.pop() {
            if body.insert(x) {
                work.extend(preds.get(&x).into_iter().flatten().copied());
            }
        }
    }
    let mut by_size = heads.clone();
    by_size.sort_by_key(|h| bodies[h].len());
    let mut inner: HashMap<usize, usize> = HashMap::new();
    for h in &by_size {
        for &x in &bodies[h] {
            inner.entry(x).or_insert(*h);
        }
    }
    let outer: HashMap<usize, Option<usize>> = heads
        .iter()
        .map(|&h| {
            let around = heads
                .iter()
                .filter(|&&g| g != h && bodies[&g].contains(&h))
                .min_by_key(|g| bodies[g].len())
                .copied();
            (h, around)
        })
        .collect();
    let member = |x: usize, region: Option<usize>| -> Member {
        let mut lp = inner.get(&x).copied();
        if lp == region {
            return Member::B(x);
        }
        while outer[&lp.expect("in a loop")] != region {
            lp = outer[&lp.expect("in a loop")];
        }
        Member::L(lp.expect("in a loop"))
    };
    let mut children: HashMap<Member, Vec<Member>> = HashMap::new();
    for &x in &rpo[1..] {
        let region = inner.get(&x).copied();
        if region == Some(x) {
            children
                .entry(member(idom[&x], outer[&x]))
                .or_default()
                .push(Member::L(x));
        } else {
            children
                .entry(member(idom[&x], region))
                .or_default()
                .push(Member::B(x));
        }
    }

    let mut lists: Vec<Vec<Raw>> = vec![Vec::new()];
    let start = if bodies.contains_key(&0) {
        Member::L(0)
    } else {
        Member::B(0)
    };
    let mut stack = vec![Task::Emit {
        out: 0,
        parent: None,
        m: start,
        depth: 0,
    }];
    while let Some(task) = stack.pop() {
        let (out, parent, m, depth) = match task {
            Task::OpenGuard { parent, m, depth } => {
                lists.push(Vec::new());
                let g = lists.len() - 1;
                lists[parent].push(Raw::Guard(m.block(), g));
                stack.push(Task::Emit {
                    out: g,
                    parent: Some(parent),
                    m,
                    depth,
                });
                continue;
            }
            Task::Emit {
                out,
                parent,
                m,
                depth,
            } => (out, parent, m, depth),
        };
        let mut below = children.get(&m).cloned().unwrap_or_default();
        below.sort_by_key(|c| pos[&c.block()]);
        let mut lbody = None;
        match m {
            Member::L(x) => {
                lists.push(Vec::new());
                let l = lists.len() - 1;
                lists[out].push(Raw::Loop(x, l));
                lbody = Some(l);
            }
            Member::B(x) => lists[out].push(Raw::Block(x)),
        }
        let is_loop = matches!(m, Member::L(_));
        if !is_loop && below.len() == 1 && succ[m.block()] == [below[0].block()] {
            stack.push(Task::Emit {
                out,
                parent,
                m: below[0],
                depth,
            });
        } else {
            let hoist = parent.is_some()
                && !below.is_empty()
                && (below.len() >= 2 || is_loop || depth >= MAX_GUARD_DEPTH);
            let nested = if hoist {
                stack.push(Task::OpenGuard {
                    parent: parent.expect("parent"),
                    m: *below.last().expect("below"),
                    depth,
                });
                &below[..below.len() - 1]
            } else {
                &below[..]
            };
            for &c in nested.iter().rev() {
                stack.push(Task::OpenGuard {
                    parent: out,
                    m: c,
                    depth: depth + 1,
                });
            }
        }
        if let (Some(l), Member::L(x)) = (lbody, m) {
            stack.push(Task::Emit {
                out: l,
                parent: None,
                m: Member::B(x),
                depth: 0,
            });
        }
    }
    Some(build(&lists, 0))
}

fn build(lists: &[Vec<Raw>], at: usize) -> Vec<Item> {
    lists[at]
        .iter()
        .map(|r| match *r {
            Raw::Block(b) => Item::Block(b),
            Raw::Guard(b, l) => Item::Guard(b, build(lists, l)),
            Raw::Loop(b, l) => Item::Loop(b, build(lists, l)),
        })
        .collect()
}

/// Nesting depth: a block is depth 0 and each guard or loop adds one (`depth`).
pub fn depth(tree: &[Item]) -> usize {
    let mut best = 0;
    let mut stack = vec![(tree, 0)];
    while let Some((items, d)) = stack.pop() {
        for it in items {
            match it {
                Item::Block(_) => best = best.max(d),
                Item::Guard(_, sub) | Item::Loop(_, sub) => {
                    best = best.max(d + 1);
                    stack.push((sub, d + 1));
                }
            }
        }
    }
    best
}

/// Strongly connected components of two or more nodes (iterative Tarjan, `_sccs`).
fn sccs(nodes: &[usize], adj: &HashMap<usize, Vec<usize>>) -> Vec<BTreeSet<usize>> {
    let (mut index, mut low) = (HashMap::new(), HashMap::new());
    let (mut on_stack, mut stack, mut out) = (BTreeSet::new(), Vec::new(), Vec::new());
    let mut nxt = 0usize;
    for &start in nodes {
        if index.contains_key(&start) {
            continue;
        }
        index.insert(start, nxt);
        low.insert(start, nxt);
        nxt += 1;
        stack.push(start);
        on_stack.insert(start);
        let mut call = vec![(start, 0usize)];
        while let Some(&mut (v, ref mut at)) = call.last_mut() {
            let edges = &adj[&v];
            let mut pushed = None;
            while *at < edges.len() {
                let w = edges[*at];
                *at += 1;
                if !index.contains_key(&w) {
                    pushed = Some(w);
                    break;
                }
                if on_stack.contains(&w) && index[&w] < low[&v] {
                    low.insert(v, index[&w]);
                }
            }
            if let Some(w) = pushed {
                index.insert(w, nxt);
                low.insert(w, nxt);
                nxt += 1;
                stack.push(w);
                on_stack.insert(w);
                call.push((w, 0));
                continue;
            }
            if low[&v] == index[&v] {
                let mut comp = BTreeSet::new();
                loop {
                    let x = stack.pop().expect("tarjan stack");
                    on_stack.remove(&x);
                    comp.insert(x);
                    if x == v {
                        break;
                    }
                }
                if comp.len() >= 2 {
                    out.push(comp);
                }
            }
            call.pop();
            if let Some(&(p, _)) = call.last() {
                if low[&v] < low[&p] {
                    low.insert(p, low[&v]);
                }
            }
        }
    }
    out
}

/// Makes an irreducible graph reducible by node splitting (`split_irreducible`, factor 2, at most 64 splits).
/// Returns the new successors and the original block each new block runs, or `None` when that would take too
/// many blocks.
pub fn split_irreducible(succ: &[Vec<usize>]) -> Option<(Vec<Vec<usize>>, Vec<usize>)> {
    let n0 = succ.len();
    if n0 == 0 {
        return Some((Vec::new(), Vec::new()));
    }
    let max_blocks = (n0 * 2).min(n0 + 64);
    let mut g: Vec<Vec<usize>> = succ.to_vec();
    let mut orig: Vec<usize> = (0..n0).collect();
    loop {
        let (rpo, back, preds) = order(&g);
        let (idom, pos) = dominators(&rpo, &preds);
        let dom = |a: usize, b: usize| dominates(&idom, &pos, a, b);
        if back.iter().all(|&(v, w)| dom(w, v)) {
            return Some((g, orig));
        }
        if g.len() >= max_blocks {
            return None;
        }
        let adj: HashMap<usize, Vec<usize>> = rpo
            .iter()
            .map(|&v| (v, g[v].iter().copied().filter(|&w| !dom(w, v)).collect()))
            .collect();
        let comps = sccs(&rpo, &adj);
        let scc = comps
            .iter()
            .min_by_key(|c| (c.len(), c.iter().map(|x| pos[x]).min().unwrap_or(0)))?;
        let pred_of = |x: usize| preds.get(&x).map_or(&[][..], Vec::as_slice);
        let entries: Vec<usize> = scc
            .iter()
            .copied()
            .filter(|&x| x == 0 || pred_of(x).iter().any(|p| !scc.contains(p)))
            .collect();
        // (region size, header position, -entry position), entry, region.
        type Choice = ((usize, usize, i64), usize, BTreeSet<usize>);
        let mut best: Option<Choice> = None;
        for &h in &entries {
            for &e in &entries {
                if e == h || e == 0 {
                    continue;
                }
                let mut region = BTreeSet::from([e]);
                let mut work = vec![e];
                while let Some(u) = work.pop() {
                    for &w in &g[u] {
                        if scc.contains(&w) && w != h && region.insert(w) {
                            work.push(w);
                        }
                    }
                }
                let key = (region.len(), pos[&h], -(pos[&e] as i64));
                if best.as_ref().is_none_or(|b| key < b.0) {
                    best = Some((key, e, region));
                }
            }
        }
        let (_, e, region) = best?;
        if g.len() + region.len() > max_blocks {
            return None;
        }
        let mut ordered: Vec<usize> = region.iter().copied().collect();
        ordered.sort_by_key(|x| pos[x]);
        let mut clone_of = HashMap::new();
        for &u in &ordered {
            clone_of.insert(u, g.len());
            orig.push(orig[u]);
            g.push(Vec::new());
        }
        for &u in &ordered {
            let edges = g[u]
                .iter()
                .map(|w| clone_of.get(w).copied().unwrap_or(*w))
                .collect();
            g[clone_of[&u]] = edges;
        }
        let ce = clone_of[&e];
        let ext: BTreeSet<usize> = pred_of(e)
            .iter()
            .copied()
            .filter(|p| !scc.contains(p))
            .collect();
        for p in ext {
            for w in g[p].iter_mut() {
                if *w == e {
                    *w = ce;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diamond_and_loop() {
        // 0 -> 1 | 2 -> 3, 3 -> 3 | end
        let succ = vec![vec![1, 2], vec![3], vec![3], vec![3]];
        let t = structure(&succ).expect("reducible");
        assert_eq!(
            t,
            vec![
                Item::Block(0),
                Item::Guard(2, vec![Item::Block(2)]),
                Item::Guard(1, vec![Item::Block(1)]),
                Item::Guard(3, vec![Item::Loop(3, vec![Item::Block(3)])]),
            ]
        );
        assert_eq!(depth(&t), 2);
    }

    #[test]
    fn irreducible_is_split() {
        // 0 -> 1 | 2, 1 -> 2, 2 -> 1: a loop with two entries.
        let succ = vec![vec![1, 2], vec![2], vec![1]];
        assert!(structure(&succ).is_none());
        let (g, orig) = split_irreducible(&succ).expect("split");
        assert_eq!(g, vec![vec![1, 3], vec![2], vec![1], vec![1]]);
        assert_eq!(orig, vec![0, 1, 2, 2]);
    }

    fn show(items: &[Item]) -> String {
        let parts: Vec<String> = items
            .iter()
            .map(|it| match it {
                Item::Block(b) => format!("b{b}"),
                Item::Guard(b, s) => format!("g{b}[{}]", show(s)),
                Item::Loop(b, s) => format!("l{b}[{}]", show(s)),
            })
            .collect();
        parts.join(",")
    }

    /// Compares with `tools/cfg_structure.py` on random graphs written by a script (CFG_CASES=path; one case per
    /// line: `succ|tree|split`).
    #[test]
    #[ignore]
    fn matches_python_on_random_graphs() {
        let Ok(path) = pl6_env::var("CFG_CASES") else {
            return;
        };
        let text = std::fs::read_to_string(path).expect("cases");
        for line in text.lines() {
            let mut f = line.split('|');
            let succ: Vec<Vec<usize>> = f
                .next()
                .expect("succ")
                .split(';')
                .map(|e| {
                    e.split(',')
                        .filter(|x| !x.is_empty())
                        .map(|x| x.parse().expect("n"))
                        .collect()
                })
                .collect();
            let tree = structure(&succ).map_or("none".into(), |t| show(&t));
            assert_eq!(tree, f.next().expect("tree"), "structure of {line}");
            let split =
                split_irreducible(&succ).map_or("none".into(), |(g, o)| format!("{g:?}{o:?}"));
            assert_eq!(split, f.next().expect("split"), "split of {line}");
        }
    }
}
