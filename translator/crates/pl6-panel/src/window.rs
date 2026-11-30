//! The game window's title, read-only through Win32 (FindWindowW + GetWindowTextW: for another process' window
//! GetWindowTextW returns the stored text without sending it a message, so a hung game cannot block the worker).

#![allow(unsafe_code)]

use windows::core::{HSTRING, PCWSTR};
use windows::Win32::UI::WindowsAndMessaging::{FindWindowW, GetWindowTextW, GetWindowThreadProcessId};

/// The title of the top-level window of class `class` and its process id, if there is one.
pub fn title_of_class(class: &str) -> Option<(String, u32)> {
    let class = HSTRING::from(class);
    unsafe {
        let hwnd = FindWindowW(&class, PCWSTR::null()).ok()?;
        if hwnd.0.is_null() {
            return None;
        }
        let mut buf = [0u16; 256];
        let n = GetWindowTextW(hwnd, &mut buf);
        let mut pid = 0u32;
        GetWindowThreadProcessId(hwnd, Some(&mut pid));
        Some((String::from_utf16_lossy(&buf[..n.max(0) as usize]), pid))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_missing_class_is_none() {
        assert!(super::title_of_class("PL6NoSuchWindowClass_7f3a").is_none());
    }
}
