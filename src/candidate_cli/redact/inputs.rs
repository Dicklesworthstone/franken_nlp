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
