use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use xiyiml::datasets::Split;
use xiyiml::datasets::glue::{Target, Targets, Task, open};
use xiyiml::datasets::vision::{fer2013, usps};

struct Input(PathBuf);

#[test]
fn squad_handles_unicode_multiple_answers_and_unanswerable_questions() {
    let src = r#"{"data":[{"paragraphs":[{"qas":[{"id":"1","question":"q","answers":[{"text":"\uD83D\uDE00","answer_start":1},{"answer_start":0,"text":"中"}]},{"id":"2","question":"?","is_impossible":true,"answers":[],"plausible_answers":[{"text":"x","answer_start":2}]}],"context":"中😀x"}],"title":"t"}],"version":"2.0"}"#;
    let input = Input::new(src);
    let rows = xiyiml::datasets::squad::squad(&input.0)
        .unwrap()
        .collect::<std::io::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(rows[0].answers.len(), 2);
    assert_eq!(rows[0].answers[0].byte_range(&rows[0].context), Some(3..7));
    assert!(rows[1].is_impossible && rows[1].answers.is_empty());
    assert_eq!(rows[1].plausible_answers.len(), 1);
    let broken = Input::new(&src.replace("\\uDE00", ""));
    assert!(
        xiyiml::datasets::squad::squad(&broken.0)
            .unwrap()
            .next()
            .unwrap()
            .is_err()
    );
}

impl Input {
    fn new(data: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "xiyi-benchmark-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&path, data).unwrap();
        Self(path)
    }
}

impl Drop for Input {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[test]
fn nine_benchmarks_preserve_text_targets_and_source_order() {
    let data = [
        (
            Task::CoLA,
            "book\t1\t\tfirst\nbook\t0\t*\tsecond\n",
            "first",
            None,
            Target::Class(1),
        ),
        (
            Task::MNLI,
            "gold_label\ta\tb\tc\td\tsentence1\tsentence2\n-\t.\t.\t.\t.\tx\ty\ncontradiction\t.\t.\t.\t.\tp\th\n",
            "p",
            Some("h"),
            Target::Class(2),
        ),
        (
            Task::MRPC,
            "\u{feff}Quality\t#1 ID\t#2 ID\t#1 String\t#2 String\n1\t1\t2\t一\t二\n",
            "一",
            Some("二"),
            Target::Class(1),
        ),
        (
            Task::QQP,
            "id\tqid1\tqid2\tquestion1\tquestion2\tis_duplicate\n3\t1\t2\t\"a\nb\"\tq\t0\n",
            "a\nb",
            Some("q"),
            Target::Class(0),
        ),
        (
            Task::QNLI,
            "index\tquestion\tsentence\tlabel\n3\tq\ts\tentailment\n",
            "q",
            Some("s"),
            Target::Class(0),
        ),
        (
            Task::RTE,
            "index\tsentence1\tsentence2\tlabel\n3\tp\th\tnot_entailment\n",
            "p",
            Some("h"),
            Target::Class(1),
        ),
        (
            Task::WNLI,
            "index\tsentence1\tsentence2\tlabel\n3\tp\th\t0\n",
            "p",
            Some("h"),
            Target::Class(0),
        ),
        (
            Task::STSB,
            "news\tfile\t2017\t2\t3.25\tp\th\n",
            "p",
            Some("h"),
            Target::Similarity(3.25),
        ),
        (
            Task::SST2,
            "sentence\tlabel\r\n happy \t1\r\n",
            "happy",
            None,
            Target::Class(1),
        ),
    ];
    for (task, data, a, b, target) in data {
        let input = Input::new(data);
        let mut rows = open(&input.0, task, Targets::Labeled).unwrap();
        let row = rows.next().unwrap().unwrap();
        assert_eq!(
            (row.sentence.as_str(), row.pair.as_deref(), row.target),
            (a, b, Some(target))
        );
        if task == Task::CoLA {
            assert_eq!(rows.next().unwrap().unwrap().sentence, "second");
        }
        assert!(rows.next().is_none());
    }
}

#[test]
fn unlabeled_tests_and_malformed_text_are_distinct() {
    let input = Input::new("index\tsentence\n0\t first \n");
    let row = open(&input.0, Task::SST2, Targets::Unlabeled)
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    assert_eq!(
        (row.target, row.id.as_deref(), row.sentence.as_str()),
        (None, Some("0"), "first")
    );
    assert!(open(&input.0, Task::SST2, Targets::Labeled).is_err());
    let input = Input::new("news\tx\ty\t0\tNaN\tp\th\n");
    assert!(
        open(&input.0, Task::STSB, Targets::Labeled)
            .unwrap()
            .next()
            .unwrap()
            .is_err()
    );
    let input = Input::new("index\ta\tb\n0\ta\tb\n");
    for task in [Task::QNLI, Task::RTE, Task::WNLI] {
        assert!(
            open(&input.0, task, Targets::Unlabeled)
                .unwrap()
                .next()
                .unwrap()
                .unwrap()
                .target
                .is_none()
        );
    }
}

#[test]
fn grayscale_tables_keep_split_labels_axis_order_and_quantization() {
    let record = (1..=256)
        .map(|i| {
            format!(
                "{i}:{}",
                if i == 1 {
                    -1
                } else if i == 2 {
                    0
                } else {
                    1
                }
            )
        })
        .collect::<Vec<_>>()
        .join(" ");
    let input = Input::new(&format!("10 {record}\n"));
    let (images, labels) = usps(&input.0).unwrap().batch(&[0]).unwrap();
    assert_eq!(labels, [9]);
    assert_eq!(images.shape(), [1, 1, 16, 16]);
    assert_eq!(&images.data()[..3], &[0.0, (127.0_f32 / 255.0) as f64, 1.0]);
    assert!(usps(&Input::new("1 3:0\n").0).is_err());

    let pixels = vec!["255"; 48 * 48].join(" ");
    let input = Input::new(&format!(
        "emotion, Usage, pixels\r\n4,Training,{pixels}\r\n2,PrivateTest,{pixels}\r\n"
    ));
    for (split, label) in [(Split::Train, 4), (Split::Test, 2)] {
        let mut rows = fer2013(&input.0, split).unwrap();
        let sample = rows.next().unwrap().unwrap();
        assert_eq!(sample.emotion, Some(label));
        assert_eq!(sample.image.shape(), [1, 48, 48]);
        assert_eq!(sample.image.data()[0], 1.0);
        assert!(rows.next().is_none());
    }
    let input = Input::new(&format!("pixels\n{pixels}\n"));
    assert!(
        fer2013(&input.0, Split::Test)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .emotion
            .is_none()
    );
    assert!(fer2013(&input.0, Split::Train).is_err());
    let input = Input::new("emotion,pixels\n7,2 3\n");
    assert!(
        fer2013(&input.0, Split::Train)
            .unwrap()
            .next()
            .unwrap()
            .is_err()
    );
}
