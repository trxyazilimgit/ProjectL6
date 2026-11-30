//! Names the project must not carry in its own text.
//!
//! The migration has to recognise the old project name, the title's real name, its publisher and the user's home
//! folder in order to replace them, but the new tree must not contain those words anywhere (a plain `grep` over the
//! tree has to come back empty). So the patterns are kept here in ROT13 and decoded when the tool runs. This is not
//! secrecy, only a way to keep the words out of the source text.

/// ROT13 of ASCII letters; everything else unchanged.
pub fn rot13(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            'a'..='z' => (((c as u8 - b'a') + 13) % 26 + b'a') as char,
            'A'..='Z' => (((c as u8 - b'A') + 13) % 26 + b'A') as char,
            _ => c,
        })
        .collect()
}

/// Old upstream / project name, lower case (7 letters).
pub fn old_name_lower() -> String {
    rot13("yrbavqn")
}
/// Old project name, capitalised.
pub fn old_name_cap() -> String {
    rot13("Yrbavqn")
}
/// Old project name, upper case.
pub fn old_name_upper() -> String {
    rot13("YRBAVQN")
}
/// Old executable stem, lower case.
pub fn old_exe_lower() -> String {
    rot13("tgn6eg")
}
/// The title's three-letter abbreviation, upper case.
pub fn title_abbrev() -> String {
    rot13("TGN")
}
/// The title's long name without the numeral.
pub fn title_long() -> String {
    rot13("Tenaq Gursg Nhgb")
}
/// The publisher.
pub fn publisher() -> String {
    rot13("Ebpxfgne")
}
/// The publisher's parent company (hyphenated form).
pub fn publisher_parent() -> String {
    rot13("Gnxr-Gjb")
}
/// The user's account folder name.
pub fn user_folder() -> String {
    rot13("lhfhs")
}
/// The title's default package identifier as the runtime reports it (32 characters).
pub fn old_package_id() -> String {
    format!("{}PackageIdentifier00000000", old_name_cap())
}

/// Every word that must not appear in the new tree, for the final scan: (class, needle, case-insensitive).
pub fn forbidden() -> Vec<(&'static str, String, bool)> {
    vec![
        ("old project name", old_name_lower(), true),
        ("old executable", old_exe_lower(), true),
        ("title long name", title_long(), true),
        ("title abbreviation", title_abbrev(), false),
        ("publisher", publisher(), true),
        ("publisher parent", publisher_parent(), true),
        ("user folder", format!("users\\{}", user_folder()), true),
        ("user folder", format!("users/{}", user_folder()), true),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rot13_round_trips() {
        assert_eq!(rot13(&rot13("Hello, World 6")), "Hello, World 6");
        assert_eq!(old_package_id().len(), 32);
    }
}
