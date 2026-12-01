//! Bind the files consumed as plaintext to the handles checked against the secret.
use std::{fs::File, io::{BufRead, BufReader, Read}, path::Path};
use crate::{candidate_cli::{CandidateError, read_input}, local_io};

pub(in crate::candidate_cli) struct Inputs {
    document: Option<File>,
    options: Option<File>,
}

impl Inputs {
    pub(in crate::candidate_cli) fn open(
        document: &Path, options: Option<&Path>, key_stdin: bool,
        mut open: impl FnMut(&Path) -> Result<File, CandidateError>,
    ) -> Result<Self, CandidateError> {
        let document = if document.as_os_str() == "-" { None } else { Some(open(document)?) };
        let options = options.map(open).transpose()?;
        let inputs = Self { document, options };
        if key_stdin {
            for file in inputs.document.iter().chain(inputs.options.iter()) {
                reject_stdin_alias(file)?;
            }
        }
        Ok(inputs)
    }

    pub(in crate::candidate_cli) fn protected(path: &Path) -> Result<File, CandidateError> {
        local_io::open_document(path).map_err(|_| CandidateError::Input)
    }

    pub(in crate::candidate_cli) fn read_document(&mut self, stdin: &mut impl Read, cap: usize)
        -> Result<String, CandidateError> {
        match &mut self.document {
            Some(file) => read_input(file, cap),
            None => read_input(stdin, cap),
        }
    }

    pub(in crate::candidate_cli) fn read_options(&mut self, cap: usize) -> Result<Option<String>, CandidateError> {
        self.options.as_mut().map(|file| read_input(file, cap)).transpose()
    }

    pub(in crate::candidate_cli) fn into_reader<R: Read + Send + 'static>(self, stdin: R, capacity: usize)
        -> Box<dyn BufRead + Send> {
        match self.document {
            Some(file) => Box::new(BufReader::with_capacity(capacity, file)),
            None => Box::new(BufReader::with_capacity(capacity, stdin)),
        }
    }
}

fn reject_stdin_alias(file: &File) -> Result<(), CandidateError> {
    if local_io::stdin_aliases(file).map_err(|_| CandidateError::Input)? {
        return Err(CandidateError::Arguments);
    }
    Ok(())
}

#[cfg(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")))]
impl Inputs {
    /// Bind both protected-job handles before decoding limits or reading a key.
    pub(in crate::candidate_cli) fn job_files(key_path: &Path, limits_path: &Path,
        key_stdin: bool, population_stdin: bool) -> Result<(File, File), CandidateError> {
        let key = local_io::open_key(key_path).map_err(|_| CandidateError::Input)?;
        let limits = Inputs::protected(limits_path)?;
        if key_stdin || population_stdin { reject_stdin_alias(&key)?; }
        if key_stdin { reject_stdin_alias(&limits)?; }
        Self::reject_job_key_alias(&key, &limits)?;
        Ok((key, limits))
    }

    fn reject_job_key_alias(key: &File, input: &File) -> Result<(), CandidateError> {
        if local_io::same_file(key, input).map_err(|_| CandidateError::Input)? {
            return Err(CandidateError::Arguments);
        }
        Ok(())
    }

    pub(in crate::candidate_cli) fn check_job_key(&self, key: &File) -> Result<(), CandidateError> {
        for file in self.document.iter().chain(self.options.iter()) {
            Self::reject_job_key_alias(key, file)?;
        }
        Ok(())
    }

    pub(in crate::candidate_cli) fn into_job_reader<R: Read + Send + 'static>(self,
        stdin: R, capacity: usize, use_retained_input: bool) -> Box<dyn BufRead + Send> {
        if use_retained_input { Box::new(std::io::empty()) } else { self.into_reader(stdin, capacity) }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::{fs, io, process::Command};

    #[test]
    fn redirected_key_is_distinct_from_held_document_and_options() {
        const CHILD: &str = "FNLP_TEST_REDACTION_STDIN_ALIAS_DIRECTORY";
        if let Some(root) = std::env::var_os(CHILD) {
            let root = std::path::PathBuf::from(root);
            let alias = root.join("key-alias");
            let document = root.join("document");
            assert!(matches!(Inputs::open(&alias, None, true, Inputs::protected),
                Err(CandidateError::Arguments)));
            assert!(matches!(Inputs::open(&document, Some(&alias), true, Inputs::protected),
                Err(CandidateError::Arguments)));
            #[cfg(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")))]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
                let job = root.join("job-key");
                fs::write(&job, [3; 32]).unwrap();
                fs::set_permissions(&job, fs::Permissions::from_mode(0o600)).unwrap();
                assert!(matches!(Inputs::job_files(&job, &job, false, false), Err(CandidateError::Arguments)));
                assert!(matches!(Inputs::job_files(&job, &alias, true, false), Err(CandidateError::Arguments)));
                let (job_key, _) = Inputs::job_files(&job, &document, true, false).unwrap();
                for (source, options) in [(&job, None), (&document, Some(job.as_path()))] {
                    let inputs = Inputs::open(source, options, true, Inputs::protected).unwrap();
                    assert!(matches!(inputs.check_job_key(&job_key), Err(CandidateError::Arguments)));
                }
            }
            let mut inputs = Inputs::open(&document, None, true, Inputs::protected).unwrap();
            // Replacing the checked pathname must never redirect a later read.
            fs::rename(&alias, &document).unwrap();
            assert_eq!(inputs.read_document(&mut io::empty(), 128).unwrap(), "original document");
            return;
        }
        let root = std::env::temp_dir().join(format!("fnlp-redaction-input-test-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        fs::write(root.join("key"), [7; 32]).unwrap();
        fs::hard_link(root.join("key"), root.join("key-alias")).unwrap();
        fs::write(root.join("document"), "original document").unwrap();
        let name = format!("{}::redirected_key_is_distinct_from_held_document_and_options",
            module_path!().split_once("::").unwrap().1);
        let output = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &name]).env(CHILD, &root)
            .stdin(File::open(root.join("key")).unwrap()).output().unwrap();
        fs::remove_dir_all(root).unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stdout));
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
    }
}
