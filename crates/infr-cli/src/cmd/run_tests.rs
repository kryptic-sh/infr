use super::*;

/// A weight file of this process's own, removed when dropped.
struct WeightFile(PathBuf);

impl WeightFile {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("infr-run-{name}-{}", std::process::id()));
        std::fs::write(&path, b"weights").expect("write the weight file");
        Self(path)
    }

    fn change(&self) {
        std::fs::write(&self.0, b"other, longer weights").expect("rewrite the weight file");
    }

    fn watch(&self) -> infr_llama::WeightWatch {
        infr_llama::WeightWatch::open(&self.0).expect("watch the weight file")
    }
}

impl Drop for WeightFile {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).ok();
    }
}

#[test]
fn a_one_shot_reply_over_unchanged_weights_is_returned() {
    let file = WeightFile::new("unchanged");
    let out = checked_one_shot(&file.watch(), || Ok("reply")).expect("nothing changed");
    assert_eq!(out, "reply");
}

#[test]
fn a_one_shot_reply_whose_weights_changed_during_generation_is_refused() {
    let file = WeightFile::new("during");
    let err = checked_one_shot(&file.watch(), || {
        file.change();
        Ok("reply")
    })
    .expect_err("the file changed while generating");
    assert!(
        err.to_string().contains("weight file changed while mapped"),
        "{err}"
    );
}

#[test]
fn a_one_shot_generation_over_changed_weights_does_not_start() {
    let file = WeightFile::new("before");
    let watch = file.watch();
    file.change();
    let mut ran = false;
    let err = checked_one_shot(&watch, || {
        ran = true;
        Ok(())
    })
    .expect_err("the file changed before generating");
    assert!(
        err.to_string().contains("weight file changed while mapped"),
        "{err}"
    );
    assert!(!ran, "the generation must not start");
}

#[test]
fn a_failed_turn_names_the_cause() {
    let e = anyhow::anyhow!("the device was lost").context("decoding");
    assert_eq!(failed_turn_line(&e), "error: decoding: the device was lost");
}
