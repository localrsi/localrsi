//! Memory limits of Linux control groups (P2-L18). Pure: the callers read the files.

use std::path::PathBuf;

/// The files that hold a memory limit for this process, from its own group up to the root of
/// each hierarchy. `membership` is `/proc/self/cgroup` and `mountinfo` is `/proc/self/mountinfo`.
/// A group without a limit of its own may lack the file.
pub fn memory_limit_files(membership: &str, mountinfo: &str) -> Vec<PathBuf> {
    let mut files = vec![];
    for mount in mountinfo.lines().filter_map(mount) {
        let group = membership.lines().find_map(|line| {
            // `0::/path` in version 2, `4:memory:/path` in version 1. A path may contain colons.
            let mut fields = line.splitn(3, ':');
            let (id, controllers, path) = (fields.next()?, fields.next()?, fields.next()?);
            let mine = if mount.v2 {
                id == "0" && controllers.is_empty()
            } else {
                controllers.split(',').any(|name| name == "memory")
            };
            mine.then_some(path)
        });
        let Some(group) = group else { continue };
        let name = if mount.v2 {
            "memory.max"
        } else {
            "memory.limit_in_bytes"
        };
        // In a container the mount can start below the root of the hierarchy. A group outside of
        // it cannot be seen, except for the one at the mount point.
        let mut below = below(group, &mount.root).unwrap_or_default();
        loop {
            let mut file = PathBuf::from(&mount.point);
            file.extend(&below);
            file.push(name);
            files.push(file);
            if below.pop().is_none() {
                break;
            }
        }
    }
    files
}

/// The parts of `group` after `root`.
fn below<'a>(group: &'a str, root: &str) -> Option<Vec<&'a str>> {
    let parts = |path: &'a str| path.split('/').filter(|part| !part.is_empty());
    let mut group = parts(group);
    for part in root.split('/').filter(|part| !part.is_empty()) {
        if group.next() != Some(part) {
            return None;
        }
    }
    let rest: Vec<&str> = group.collect();
    // Seen from inside a namespace, a group outside of it starts with `..`.
    (!rest.contains(&"..")).then_some(rest)
}

struct Mount {
    v2: bool,
    root: String,
    point: String,
}

/// `36 25 0:31 /docker/a /sys/fs/cgroup/memory rw shared:9 - cgroup cgroup rw,memory`
fn mount(line: &str) -> Option<Mount> {
    let (place, kind) = line.split_once(" - ")?;
    let mut kind = kind.split(' ');
    let v2 = match kind.next()? {
        "cgroup2" => true,
        "cgroup" if kind.nth(1)?.split(',').any(|option| option == "memory") => false,
        _ => return None,
    };
    let mut place = place.split(' ').skip(3).map(unescape);
    Some(Mount {
        v2,
        root: place.next()?,
        point: place.next()?,
    })
}

/// `mountinfo` writes space, tab, newline and backslash as `\040`, `\011`, `\012` and `\134`.
fn unescape(text: &str) -> String {
    let mut parts = text.split('\\');
    let mut plain = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        let code = part
            .get(..3)
            .and_then(|code| u8::from_str_radix(code, 8).ok());
        match (code, part.get(3..)) {
            (Some(code), Some(rest)) if code.is_ascii() => {
                plain.push(char::from(code));
                plain.push_str(rest);
            }
            _ => {
                plain.push('\\');
                plain.push_str(part);
            }
        }
    }
    plain
}

/// The smallest limit. `None`: no group has one.
pub fn smallest_limit<'a>(files: impl IntoIterator<Item = &'a str>) -> Option<u64> {
    files.into_iter().filter_map(limit).min()
}

/// Version 2 says `max` for no limit. Version 1 says 2^63 rounded down to a page.
fn limit(text: &str) -> Option<u64> {
    let bytes: u64 = text.trim().parse().ok()?;
    (1..1 << 62).contains(&bytes).then_some(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files(membership: &str, mountinfo: &str) -> Vec<String> {
        memory_limit_files(membership, mountinfo)
            .into_iter()
            .map(|path| path.to_str().unwrap().to_owned())
            .collect()
    }

    #[test]
    fn p2_l18_version_2_goes_from_the_own_group_to_the_root() {
        let mountinfo = "22 27 0:21 / /proc rw,nosuid - proc proc rw\n\
                         29 23 0:26 / /sys/fs/cgroup rw,nosuid shared:4 - cgroup2 cgroup2 rw\n";
        assert_eq!(
            files("0::/user.slice/user-1000.slice/a:b.scope\n", mountinfo),
            [
                "/sys/fs/cgroup/user.slice/user-1000.slice/a:b.scope/memory.max",
                "/sys/fs/cgroup/user.slice/user-1000.slice/memory.max",
                "/sys/fs/cgroup/user.slice/memory.max",
                "/sys/fs/cgroup/memory.max",
            ]
        );
        // In a container with a namespace of its own.
        assert_eq!(files("0::/\n", mountinfo), ["/sys/fs/cgroup/memory.max"]);
        // Moved out of the namespace.
        assert_eq!(
            files("0::/../../other\n", mountinfo),
            ["/sys/fs/cgroup/memory.max"]
        );
    }

    #[test]
    fn p2_l18_version_1_uses_the_memory_hierarchy_only() {
        let membership = "12:cpu,cpuacct:/docker/f00\n4:memory:/docker/f00\n0::/docker/f00\n";
        let host = "30 25 0:27 / /sys/fs/cgroup/cpu,cpuacct rw - cgroup cgroup rw,cpu,cpuacct\n\
                    36 25 0:31 / /sys/fs/cgroup/memory rw shared:9 - cgroup cgroup rw,memory\n";
        assert_eq!(
            files(membership, host),
            [
                "/sys/fs/cgroup/memory/docker/f00/memory.limit_in_bytes",
                "/sys/fs/cgroup/memory/docker/memory.limit_in_bytes",
                "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            ]
        );
        // Docker mounts the group of the container itself.
        let container = "36 25 0:31 /docker/f00 /sys/fs/cgroup/memory ro - cgroup cgroup rw,memory";
        let own = ["/sys/fs/cgroup/memory/memory.limit_in_bytes"];
        assert_eq!(files(membership, container), own);
        // `/docker/f0` is another group and not a parent.
        let sibling = "36 25 0:31 /docker/f0 /sys/fs/cgroup/memory ro - cgroup cgroup rw,memory";
        assert_eq!(files(membership, sibling), own);
    }

    #[test]
    fn p2_l18_both_versions_can_be_mounted() {
        let mountinfo = "36 25 0:31 / /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n\
                         42 25 0:39 / /sys/fs/cgroup/unified rw - cgroup2 cgroup2 rw\n";
        assert_eq!(
            files("4:memory:/a\n0::/b\n", mountinfo),
            [
                "/sys/fs/cgroup/memory/a/memory.limit_in_bytes",
                "/sys/fs/cgroup/memory/memory.limit_in_bytes",
                "/sys/fs/cgroup/unified/b/memory.max",
                "/sys/fs/cgroup/unified/memory.max",
            ]
        );
    }

    #[test]
    fn escapes_in_mount_points_are_undone() {
        assert_eq!(unescape(r"/a\040b\134c"), r"/a b\c");
        assert_eq!(unescape(r"/a\9\04"), r"/a\9\04");
        assert_eq!(unescape(r"/ä\é"), r"/ä\é");
    }

    #[test]
    fn nonsense_has_no_files() {
        for text in [
            "",
            "\n",
            "0::",
            "a b - c",
            " - cgroup2",
            "::::",
            "1 2 3 - cgroup2 x y",
        ] {
            assert_eq!(files(text, text), [""; 0]);
            assert_eq!(files("0::/a", text), [""; 0]);
        }
    }

    #[test]
    fn p2_l18_the_smallest_limit_counts() {
        assert_eq!(
            smallest_limit(["max\n", "8589934592\n", "17179869184\n"]),
            Some(8 << 30)
        );
        // No limit: version 2, version 1 with pages of 4 KiB and of 64 KiB.
        let none = ["max\n", "9223372036854771712\n", "9223372036854710272\n"];
        assert_eq!(smallest_limit(none), None);
        assert_eq!(
            smallest_limit(["", "0", "-1", "lots", "18446744073709551616"]),
            None
        );
        assert_eq!(smallest_limit([]), None);
    }
}
