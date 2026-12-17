//! Canonical RAM: pure commit, in an order Windows accepts without flinching.
//!
//! `VirtualAlloc` commit = demand-zero-fill pages. The data EXISTS here
//! and the process remains an ordinary process: commit does not touch
//! VRAM budget, does not wake VidMm, requires no privileges.

use crate::{XaError, XaResult};
use windows::Win32::System::Memory::{
    VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
};

#[cfg(target_arch = "x86_64")]
const GRANULARITY: u64 = 4096;

pub fn align_up(size: u64) -> u64 {
    (size + GRANULARITY - 1) / GRANULARITY * GRANULARITY
}

/// Commit in RAM: reserve+commit in one go (O(1) in address space;
/// demand only materializes touched pages — which is exactly what we
/// want: existing costs only the RSS of what the client actually uses).
pub fn commit(size: u64) -> XaResult<*mut u8> {
    let aligned = align_up(size);
    unsafe {
        let ptr = VirtualAlloc(
            None,
            aligned as usize,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        );
        if ptr.is_null() {
            return Err(XaError::OutOfRam);
        }
        Ok(ptr as *mut u8)
    }
}

/// Decommit (releases the whole region back to the OS).
pub fn decommit(va: *mut u8, _size: u64) -> XaResult<()> {
    unsafe {
        if VirtualFree(va as _, 0, MEM_RELEASE).is_err() {
            return Err(XaError::OutOfRam);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_up_rounds_to_page() {
        assert_eq!(align_up(1), GRANULARITY);
        assert_eq!(align_up(GRANULARITY), GRANULARITY);
        assert_eq!(align_up(GRANULARITY + 1), GRANULARITY * 2);
        assert_eq!(align_up(0), 0);
    }

    #[test]
    fn commit_write_read_decommit() {
        let size = 3 * GRANULARITY + 128;
        let va = commit(size).expect("commit");
        unsafe {
            for i in 0..size as usize {
                *va.add(i) = (i % 251) as u8;
            }
            for i in 0..size as usize {
                assert_eq!(*va.add(i), (i % 251) as u8);
            }
        }
        decommit(va, size).expect("decommit");
    }

    #[test]
    fn commit_many_regions_are_distinct() {
        let n = 64;
        let size = GRANULARITY;
        let mut ptrs = Vec::new();
        for _ in 0..n {
            let va = commit(size).expect("commit");
            unsafe { *va = 0xAA; }
            ptrs.push(va);
        }
        // Distinct addresses (the OS does not reuse a live region).
        for i in 0..n {
            for j in (i + 1)..n {
                assert_ne!(ptrs[i], ptrs[j]);
            }
        }
        for va in ptrs {
            decommit(va, size).expect("decommit");
        }
    }

    #[test]
    fn large_commit_4gib_succeeds_touching_first_page_only() {
        // Demand materializes only what is touched: 4 GiB committed, 1 page touched.
        let size = 4u64 << 30;
        let va = commit(size).expect("commit 4 GiB");
        unsafe { *va = 0xAB; assert_eq!(*va, 0xAB); }
        // Touches the last page too (address space, not RSS).
        unsafe { *va.add((size - 1) as usize) = 0xCD; assert_eq!(*va.add((size - 1) as usize), 0xCD); }
        decommit(va, size).expect("decommit");
    }
}
