//! Free space of the file system of the working directory.

use std::time::Duration;

/// Bytes that a process without special rights can still write. Blocks for as long as the file
/// system takes, which has no limit when it is on a server that has gone.
pub fn free_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        // `statvfs` counts blocks in 32 bits here and starts again from 0 at 16 TiB.
        let fs = rustix::fs::statfs(".").ok()?;
        fs.f_bavail.checked_mul(u64::from(fs.f_bsize))
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let fs = rustix::fs::statvfs(".").ok()?;
        fs.f_bavail.checked_mul(fs.f_frsize)
    }
    #[cfg(not(unix))]
    None
}

/// The same with a limit. A thread that hangs is left behind and does not hold up the end of the
/// process, as one of the runtime's blocking threads would. For a process that asks once.
pub async fn free_bytes_within(limit: Duration) -> Option<u64> {
    let (tell, told) = tokio::sync::oneshot::channel();
    std::thread::Builder::new()
        .name("free-disk".to_owned())
        .spawn(move || tell.send(free_bytes()))
        .ok()?;
    tokio::time::timeout(limit, told).await.ok()?.ok()?
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// `df` is the reference. Other programs write to the disk between the two readings.
    #[tokio::test]
    async fn p2_m1_the_free_space_is_the_one_that_df_shows() {
        let df = std::process::Command::new("/bin/df")
            .args(["-Pk", "."])
            .output()
            .unwrap();
        let text = String::from_utf8(df.stdout).unwrap();
        // The file system name may contain spaces, so count from the percentage.
        let words: Vec<&str> = text.lines().nth(1).unwrap().split_whitespace().collect();
        let used = words.iter().position(|word| word.ends_with('%')).unwrap();
        let shown = words[used - 1].parse::<u64>().unwrap() * 1_024;
        let free = free_bytes_within(Duration::from_secs(20)).await.unwrap();
        assert!(free.abs_diff(shown) < 4 << 30, "{free} and {shown}");
    }
}
