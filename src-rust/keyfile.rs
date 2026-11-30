//! Writing key files without clobbering existing ones and without ever
//! exposing the private key to other users.

use ssh_key::rand_core::{OsRng, RngCore};
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// Fails if any of the paths already exist, so that a long search is not
/// started only to be refused at the very end.
pub fn check_not_exists(paths: &[&Path]) -> io::Result<()> {
    for path in paths {
        match fs::symlink_metadata(path) {
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    format!("{} already exists (use -f to overwrite)", path.display()),
                ))
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Writes `data` to `path`.
///
/// Private files are created readable by the current user only, and the
/// restriction is applied atomically at creation rather than afterwards.
/// Without `force` the call fails if `path` exists. With `force` the data is
/// written to a new file beside it and renamed over the old one, so the old
/// file's permissions are never inherited.
pub fn write_key_file(path: &Path, data: &[u8], private: bool, force: bool) -> io::Result<()> {
    if !force {
        return write_exclusive(path, data, private);
    }
    let mut suffix = [0u8; 8];
    OsRng.fill_bytes(&mut suffix);
    let hex: String = suffix.iter().map(|b| format!("{b:02x}")).collect();
    let mut tmp_name = path.as_os_str().to_owned();
    tmp_name.push(format!(".tmp-{hex}"));
    let tmp = PathBuf::from(tmp_name);

    write_exclusive(&tmp, data, private)?;
    fs::rename(&tmp, path).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })
}

fn write_exclusive(path: &Path, data: &[u8], private: bool) -> io::Result<()> {
    let mut file = create_exclusive(path, private)?;
    let written = file.write_all(data).and_then(|()| file.sync_all());
    drop(file);
    if written.is_err() {
        let _ = fs::remove_file(path);
    }
    written
}

/// Writes the private key and then the public key.
pub fn save_key_pair(
    private_path: &Path,
    public_path: &Path,
    private_pem: &[u8],
    public_line: &[u8],
    force: bool,
) -> io::Result<()> {
    write_key_file(private_path, private_pem, true, force)
        .map_err(|e| io::Error::new(e.kind(), format!("writing private key: {e}")))?;
    write_key_file(public_path, public_line, false, force).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!(
                "writing public key (private key was written to {}): {e}",
                private_path.display()
            ),
        )
    })
}

/// Creates a new file, failing if the path already exists (`create_new` also
/// refuses to follow a symlink). Private files get mode 0600 at creation, so
/// there is no window in which they are readable by others.
#[cfg(unix)]
fn create_exclusive(path: &Path, private: bool) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(if private { 0o600 } else { 0o644 })
        .open(path)
}

/// Creates a new file, failing if the path already exists.
///
/// Windows has no file mode bits, so a private file is created with an
/// explicit access list instead: inheritance from the parent folder is turned
/// off and only the current user, SYSTEM and Administrators are granted
/// access. This is the layout OpenSSH for Windows expects of a private key.
/// The access list is supplied to `CreateFileW`, so it applies from the moment
/// the file exists.
#[cfg(windows)]
fn create_exclusive(path: &Path, private: bool) -> io::Result<File> {
    if !private {
        return fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path);
    }
    windows::create_private(path)
}

#[cfg(not(any(unix, windows)))]
fn create_exclusive(path: &Path, _private: bool) -> io::Result<File> {
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
}

#[cfg(windows)]
mod windows {
    use std::fs::File;
    use std::io;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::FromRawHandle;
    use std::path::Path;
    use std::ptr::null_mut;

    use windows_sys::Win32::Foundation::{
        CloseHandle, LocalFree, GENERIC_WRITE, HANDLE, INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::Security::Authorization::{
        ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW,
        SDDL_REVISION_1,
    };
    use windows_sys::Win32::Security::{
        GetTokenInformation, TokenUser, PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES, TOKEN_QUERY,
        TOKEN_USER,
    };
    use windows_sys::Win32::Storage::FileSystem::{CreateFileW, CREATE_NEW, FILE_ATTRIBUTE_NORMAL};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    /// Returns the current user's SID in string form ("S-1-5-21-...").
    pub(super) fn current_user_sid() -> io::Result<String> {
        // SAFETY: every pointer handed to the API is valid for the stated
        // length, and each handle or allocation obtained is released exactly
        // once on every path.
        unsafe {
            let mut token: HANDLE = null_mut();
            if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) == 0 {
                return Err(io::Error::last_os_error());
            }

            let mut len = 0u32;
            GetTokenInformation(token, TokenUser, null_mut(), 0, &mut len);
            // u64 storage keeps the buffer aligned for TOKEN_USER.
            let mut buffer = vec![0u64; (len as usize).div_ceil(8).max(1)];
            let ok =
                GetTokenInformation(token, TokenUser, buffer.as_mut_ptr().cast(), len, &mut len);
            let token_err = io::Error::last_os_error();
            CloseHandle(token);
            if ok == 0 {
                return Err(token_err);
            }

            let user = &*(buffer.as_ptr() as *const TOKEN_USER);
            let mut sid_text: *mut u16 = null_mut();
            if ConvertSidToStringSidW(user.User.Sid, &mut sid_text) == 0 {
                return Err(io::Error::last_os_error());
            }
            let mut n = 0;
            while *sid_text.add(n) != 0 {
                n += 1;
            }
            let sid = String::from_utf16_lossy(std::slice::from_raw_parts(sid_text, n));
            LocalFree(sid_text.cast());
            Ok(sid)
        }
    }

    pub(super) fn create_private(path: &Path) -> io::Result<File> {
        let sddl = wide(&format!(
            "D:P(A;;FA;;;{})(A;;FA;;;SY)(A;;FA;;;BA)",
            current_user_sid()?
        ));
        let wide_path: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();

        // SAFETY: `sddl` and `wide_path` are NUL-terminated and outlive the
        // calls; the security descriptor is freed once CreateFileW returns;
        // the returned handle is owned by the File.
        unsafe {
            let mut descriptor: PSECURITY_DESCRIPTOR = null_mut();
            if ConvertStringSecurityDescriptorToSecurityDescriptorW(
                sddl.as_ptr(),
                SDDL_REVISION_1,
                &mut descriptor,
                null_mut(),
            ) == 0
            {
                return Err(io::Error::last_os_error());
            }
            let attributes = SECURITY_ATTRIBUTES {
                nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
                lpSecurityDescriptor: descriptor,
                bInheritHandle: 0,
            };
            let handle = CreateFileW(
                wide_path.as_ptr(),
                GENERIC_WRITE,
                0,
                &attributes,
                CREATE_NEW,
                FILE_ATTRIBUTE_NORMAL,
                null_mut(),
            );
            let create_err = io::Error::last_os_error();
            LocalFree(descriptor);
            if handle == INVALID_HANDLE_VALUE {
                return Err(create_err);
            }
            Ok(File::from_raw_handle(handle as _))
        }
    }

    /// Reads back a file's access list in SDDL form.
    #[cfg(test)]
    pub(super) fn read_dacl_sddl(path: &Path) -> io::Result<String> {
        use windows_sys::Win32::Security::Authorization::{
            ConvertSecurityDescriptorToStringSecurityDescriptorW, GetNamedSecurityInfoW,
            SE_FILE_OBJECT,
        };
        use windows_sys::Win32::Security::DACL_SECURITY_INFORMATION;

        let wide_path: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: as above; both allocations are released with LocalFree.
        unsafe {
            let mut descriptor: PSECURITY_DESCRIPTOR = null_mut();
            let status = GetNamedSecurityInfoW(
                wide_path.as_ptr(),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION,
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                &mut descriptor,
            );
            if status != 0 {
                return Err(io::Error::from_raw_os_error(status as i32));
            }
            let mut text: *mut u16 = null_mut();
            let ok = ConvertSecurityDescriptorToStringSecurityDescriptorW(
                descriptor,
                SDDL_REVISION_1,
                DACL_SECURITY_INFORMATION,
                &mut text,
                null_mut(),
            );
            let err = io::Error::last_os_error();
            LocalFree(descriptor);
            if ok == 0 {
                return Err(err);
            }
            let mut n = 0;
            while *text.add(n) != 0 {
                n += 1;
            }
            let sddl = String::from_utf16_lossy(std::slice::from_raw_parts(text, n));
            LocalFree(text.cast());
            Ok(sddl)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh, empty directory under the system temp folder.
    fn temp_dir(tag: &str) -> PathBuf {
        let mut suffix = [0u8; 8];
        OsRng.fill_bytes(&mut suffix);
        let hex: String = suffix.iter().map(|b| format!("{b:02x}")).collect();
        let dir = std::env::temp_dir().join(format!("ssh-keygen-test-{tag}-{hex}"));
        fs::create_dir(&dir).unwrap();
        dir
    }

    #[test]
    fn refuses_to_overwrite_without_force() {
        let dir = temp_dir("overwrite");
        let (private, public) = (dir.join("key"), dir.join("key.pub"));

        check_not_exists(&[&private, &public]).unwrap();
        save_key_pair(&private, &public, b"PRIVATE-1", b"PUBLIC-1\n", false).unwrap();
        assert!(check_not_exists(&[&private, &public]).is_err());

        let err = save_key_pair(&private, &public, b"PRIVATE-2", b"PUBLIC-2\n", false).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&private).unwrap(), b"PRIVATE-1");

        save_key_pair(&private, &public, b"PRIVATE-3", b"PUBLIC-3\n", true).unwrap();
        assert_eq!(fs::read(&private).unwrap(), b"PRIVATE-3");
        assert_eq!(fs::read(&public).unwrap(), b"PUBLIC-3\n");
        assert_eq!(
            fs::read_dir(&dir).unwrap().count(),
            2,
            "temporary files left behind"
        );

        fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn private_key_is_mode_600_even_when_replacing_a_loose_file() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("mode");
        let path = dir.join("key");

        fs::write(&path, b"old").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        write_key_file(&path, b"new", true, true).unwrap();
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );

        let fresh = dir.join("fresh");
        write_key_file(&fresh, b"new", true, false).unwrap();
        assert_eq!(
            fs::metadata(&fresh).unwrap().permissions().mode() & 0o777,
            0o600
        );

        fs::remove_dir_all(&dir).unwrap();
    }

    /// The private key must carry a protected access list (no inheritance from
    /// the folder) with exactly three entries: user, SYSTEM, Administrators.
    #[cfg(windows)]
    #[test]
    fn private_key_access_list_is_restricted() {
        let dir = temp_dir("acl");
        let path = dir.join("key");
        write_key_file(&path, b"secret", true, false).unwrap();

        let sddl = windows::read_dacl_sddl(&path).unwrap();
        let user = windows::current_user_sid().unwrap();
        assert!(
            sddl.contains("D:P"),
            "not protected from inheritance: {sddl}"
        );
        assert_eq!(sddl.matches("(A;").count(), 3, "unexpected entries: {sddl}");
        for want in [user.as_str(), ";SY)", ";BA)"] {
            assert!(sddl.contains(want), "missing {want}: {sddl}");
        }
        assert!(!sddl.contains("(D;") && !sddl.contains(";ID;"), "{sddl}");

        // Replacing an existing file with force must keep the restricted list.
        write_key_file(&path, b"secret2", true, true).unwrap();
        assert_eq!(windows::read_dacl_sddl(&path).unwrap(), sddl);

        fs::remove_dir_all(&dir).unwrap();
    }
}
