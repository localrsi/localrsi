//! Directories and files that only their owner can read (`02` section 6.1, NFR-018). The stores
//! and the composition root create everything below a project directory through this module.

use std::{
    fs::{self, DirBuilder, File, OpenOptions},
    io::{self, Write as _},
    path::{Path, PathBuf},
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};

/// What `localrsi` itself creates directly below a project directory.
const OURS: [&str; 8] = [
    "adapters",
    "bench",
    "cluster",
    "opening",
    "pretrain-splits",
    "programs",
    "replays",
    "runs",
];

/// Creates `dir`, which is `project` or lies below it. Every directory from `project` down gets
/// mode `0700`, also one that exists with a wider mode. Nothing above `project` is changed.
pub fn dir_in(project: &Path, dir: &Path) -> io::Result<()> {
    build(dir)?;
    tighten_project(project)?;
    let mut path = project.to_path_buf();
    for part in dir.strip_prefix(project).unwrap_or(Path::new("")).iter() {
        path.push(part);
        tighten(&path)?;
    }
    Ok(())
}

/// Closes a project directory that an earlier version, or the operator, left open to others: the
/// directory itself, what [`OURS`] names in it, and each run. Creates nothing.
pub fn close(project: &Path) -> io::Result<()> {
    if !project.is_dir() || !tighten_project(project)? {
        return Ok(());
    }
    for name in OURS {
        let dir = project.join(name);
        // A symbolic link leads to a directory that the operator chose.
        if !fs::symlink_metadata(&dir).is_ok_and(|found| found.is_dir()) {
            continue;
        }
        tighten(&dir)?;
        if matches!(name, "runs" | "replays") {
            for entry in fs::read_dir(&dir)? {
                let entry = entry?;
                if entry.file_type()?.is_dir() {
                    tighten(&entry.path())?;
                }
            }
        }
    }
    Ok(())
}

/// Creates missing directories with mode `0700`. An existing one keeps its mode.
pub fn build(dir: &Path) -> io::Result<()> {
    let mut builder = DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(dir)
}

/// An empty file with mode `0600`, also in place of a wider one.
pub fn create(path: &Path) -> io::Result<File> {
    let file = private(OpenOptions::new().write(true).create(true).truncate(true)).open(path)?;
    narrow(&file)?;
    Ok(file)
}

/// Makes a file and its SQLite side files `0600` before a database opens them. SQLite gives the
/// side files that it creates the mode of the database.
///
/// A file that exists is never opened here, only its mode is changed. The locks of SQLite belong to
/// the process, and closing any handle to the file ends all of them. Another connection of this
/// process may have it open, and the next process would then take the database for abandoned.
pub fn database(path: &Path) -> io::Result<()> {
    // Between the creation of a file and its close nobody else in this process may open it.
    static CREATING: Mutex<()> = Mutex::new(());
    let _creating = CREATING.lock().unwrap_or_else(PoisonError::into_inner);
    match private(OpenOptions::new().append(true).create_new(true)).open(path) {
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => narrow_at(path)?,
        done => drop(done?),
    }
    for side in ["-wal", "-shm"] {
        let mut name = path.as_os_str().to_owned();
        name.push(side);
        match narrow_at(Path::new(&name)) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            done => done?,
        }
    }
    Ok(())
}

/// Mode `0600`, through a synced temporary file, a rename and a sync of the directory (`11`, L-3).
/// A reader never sees half a file, and after a crash or a power cut the path holds the old bytes
/// or the new ones. Missing directories are created with mode `0700`.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let name = path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "the path names no file"))?;
    build(dir)?;
    let temporary = dir.join(format!(
        ".{}.{}.{}.tmp",
        name.to_string_lossy(),
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let write = || {
        let mut file = create(&temporary)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&temporary, path)
    };
    if let Err(error) = write() {
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }
    sync_dir(dir)
}

/// The rename of a file in `dir` is durable after this.
pub fn sync_dir(dir: &Path) -> io::Result<()> {
    match File::open(dir)?.sync_all() {
        // Some network and FAT file systems cannot sync a directory.
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::Unsupported | io::ErrorKind::InvalidInput
            ) =>
        {
            Ok(())
        }
        done => done,
    }
}

fn private(options: &mut OpenOptions) -> &mut OpenOptions {
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(options, 0o600);
    options
}

/// `false` for a directory that is not ours to close: one that is, or holds, the working or the
/// home directory (`--project .`), or that belongs to somebody else (`--project /tmp`).
fn tighten_project(project: &Path) -> io::Result<bool> {
    let project = fs::canonicalize(project)?;
    let shared = [
        std::env::current_dir().ok(),
        std::env::var_os("HOME").map(PathBuf::from),
    ];
    for dir in shared.into_iter().flatten() {
        if fs::canonicalize(dir).is_ok_and(|dir| dir.starts_with(&project)) {
            return Ok(false);
        }
    }
    match tighten(&project) {
        Err(error) if error.kind() == io::ErrorKind::PermissionDenied => Ok(false),
        done => done.map(|()| true),
    }
}

#[cfg(unix)]
fn tighten(dir: &Path) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt as _;
    if fs::metadata(dir)?.permissions().mode() & 0o077 == 0 {
        return Ok(());
    }
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
}

/// As [`narrow`], for a file that must not be opened.
#[cfg(unix)]
fn narrow_at(path: &Path) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt as _;
    if fs::metadata(path)?.permissions().mode() & 0o077 == 0 {
        return Ok(());
    }
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))
}

#[cfg(unix)]
fn narrow(file: &File) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt as _;
    if file.metadata()?.permissions().mode() & 0o077 == 0 {
        return Ok(());
    }
    file.set_permissions(fs::Permissions::from_mode(0o600))
}

#[cfg(not(unix))]
fn tighten(_: &Path) -> io::Result<()> {
    Ok(())
}

#[cfg(not(unix))]
fn narrow_at(path: &Path) -> io::Result<()> {
    fs::metadata(path).map(|_| ())
}

#[cfg(not(unix))]
fn narrow(_: &File) -> io::Result<()> {
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use std::os::unix::fs::PermissionsExt as _;

    use super::*;

    fn mode(path: &Path) -> u32 {
        fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    fn open_dir(path: &Path) {
        fs::create_dir_all(path).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }

    /// Audit M-1. The parent of the project belongs to the operator.
    #[test]
    fn m1_directories_from_the_project_down_are_closed_and_nothing_above_it() {
        let home = tempfile::tempdir().unwrap();
        let project = home.path().join("outer/p");
        open_dir(&home.path().join("outer"));
        open_dir(&project);
        open_dir(&project.join("runs"));
        open_dir(&project.join("runs/old"));
        open_dir(&project.join("data"));

        dir_in(&project, &project.join("runs/new")).unwrap();
        assert_eq!(mode(&home.path().join("outer")), 0o755);
        assert_eq!(mode(&project), 0o700);
        assert_eq!(mode(&project.join("runs")), 0o700);
        assert_eq!(mode(&project.join("runs/new")), 0o700);

        assert_eq!(mode(&project.join("runs/old")), 0o755);
        close(&project).unwrap();
        assert_eq!(mode(&project.join("runs/old")), 0o700);
        assert_eq!(mode(&project.join("data")), 0o755, "not ours");
        close(&home.path().join("missing")).unwrap();
        assert!(!home.path().join("missing").exists());
    }

    /// Audit M-1: `--project .` must not close the operator's own directory.
    #[test]
    fn m1_a_directory_that_holds_the_working_directory_keeps_its_mode() {
        let here = std::env::current_dir().unwrap();
        let before = mode(&here);
        assert!(!tighten_project(&here).unwrap());
        assert!(!tighten_project(here.parent().unwrap()).unwrap());
        assert_eq!(mode(&here), before);
    }

    /// Audits M-1 and L-3.
    #[test]
    fn m1_l3_files_are_private_and_whole() {
        let home = tempfile::tempdir().unwrap();
        let file = home.path().join("a/b/receipt.json");
        write_atomic(&file, b"one").unwrap();
        assert_eq!(mode(&file), 0o600);
        assert_eq!(mode(&home.path().join("a")), 0o700);
        fs::set_permissions(&file, fs::Permissions::from_mode(0o644)).unwrap();
        write_atomic(&file, b"two").unwrap();
        assert_eq!(fs::read(&file).unwrap(), b"two");
        assert_eq!(mode(&file), 0o600);
        // A failed write leaves the old bytes and no temporary file.
        fs::create_dir(home.path().join("a/b/taken")).unwrap();
        assert!(write_atomic(&home.path().join("a/b/taken"), b"x").is_err());
        assert_eq!(fs::read_dir(home.path().join("a/b")).unwrap().count(), 2);

        let base = home.path().join("x.db");
        for side in ["x.db", "x.db-wal", "x.db-shm"] {
            let side = home.path().join(side);
            fs::write(&side, b"kept").unwrap();
            fs::set_permissions(&side, fs::Permissions::from_mode(0o644)).unwrap();
        }
        database(&base).unwrap();
        for side in ["x.db", "x.db-wal", "x.db-shm"] {
            assert_eq!(mode(&home.path().join(side)), 0o600, "{side}");
            assert_eq!(fs::read(home.path().join(side)).unwrap(), b"kept");
        }
        // Nobody can open this one, and it need not be opened (see `database`).
        fs::set_permissions(&base, fs::Permissions::from_mode(0o000)).unwrap();
        database(&base).unwrap();
        assert_eq!(mode(&base), 0o000);
        fs::set_permissions(&base, fs::Permissions::from_mode(0o644)).unwrap();
        create(&base).unwrap();
        assert_eq!(mode(&base), 0o600);
    }
}
