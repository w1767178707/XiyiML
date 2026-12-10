use std::{
    fs, io,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
use xiyiml::datasets::{
    Split,
    text::{self, Classification::*, CorpusSplit, LanguageModel, Multi30kSource},
};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "xiyi-text-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn write(&self, name: &str, bytes: &[u8]) {
        let file = self.0.join(name);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, bytes).unwrap()
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn iwslt_pairs_xml_segments_and_rejects_misalignment() -> io::Result<()> {
    use text::iwslt::{Edition, Set};
    let dir = Temp::new();
    for (edition, year) in [(Edition::Iwslt2016, 16), (Edition::Iwslt2017, 17)] {
        let write = |language, id, value| {
            dir.write(&format!("IWSLT{year}.TED.dev2010.de-en.{language}.xml"),format!("<mteval><srcset><doc docid=\"d\"><seg id=\"{id}\">{value}</seg></doc></srcset></mteval>").as_bytes())
        };
        write("de", 1, "A &amp; B");
        write("en", 1, "OK");
        let rows = edition
            .open(&dir.0, "de", "en", Set::Dev2010)?
            .collect::<io::Result<Vec<_>>>()?;
        assert_eq!(rows, [("A & B\n".into(), "OK\n".into())]);
        write("en", 2, "OK");
        assert!(
            edition
                .open(&dir.0, "de", "en", Set::Dev2010)?
                .next()
                .unwrap()
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn cnn_split_urls_select_articles_and_highlights() -> io::Result<()> {
    let dir = Temp::new();
    dir.write(
        "urls",
        b"https://example.org/news/1\nhttps://missing.test\n",
    );
    dir.write(
        "b497a004fd93ba4fbb2d3bd4ecb654141debeb85.story",
        b"An article\n@highlight\nA summary!\n",
    );
    let rows = xiyiml::datasets::cnndm::open(&dir.0, dir.0.join("urls"))?
        .collect::<io::Result<Vec<_>>>()?;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].article, "An article .");
    assert_eq!(rows[0].highlights, "A summary!");
    Ok(())
}

#[test]
fn cc100_language_codes_and_enwik9_markup() -> io::Result<()> {
    let t = Temp::new();
    t.write("zh-Hans.txt", "一。\r\n\r\n二。".as_bytes());
    assert_eq!(
        text::cc100(&t.0, "zh-Hans")?.collect::<io::Result<Vec<_>>>()?,
        [
            ("zh-Hans", "一。".to_owned()),
            ("zh-Hans", String::new()),
            ("zh-Hans", "二。".to_owned())
        ]
    );
    assert!(text::cc100(&t.0, "../en").is_err());
    t.write("enwik9", b"<text>hello &amp; bye</text>\n\nlast");
    assert_eq!(
        text::enwik9(t.0.join("enwik9"))?.collect::<io::Result<Vec<_>>>()?,
        ["<text>hello &amp; bye</text>", "", "last"]
    );
    Ok(())
}

#[test]
fn csv_classification_preserves_labels_fields_and_quoted_records() -> io::Result<()> {
    let tmp = Temp::new();
    for (kind, csv, expected) in [
        (
            AgNews,
            "\"4\",\"it says \"\"yes\"\"\",\"a,b\r\nc\"\r\n",
            "it says \"yes\" a,b\r\nc",
        ),
        (Dbpedia, "14,title,word", "title word"),
        (SogouNews, "5,标题,新闻", "标题 新闻"),
        (AmazonReviewFull, "5,,body", " body"),
        (AmazonReviewPolarity, "2,t,b", "t b"),
        (YelpReviewFull, "5,body\n", "body"),
        (YelpReviewPolarity, "2,\"\"\n", ""),
        (YahooAnswers, "10,t,,a", "t  a"),
    ] {
        tmp.write("train.csv", csv.as_bytes());
        let rows = kind
            .open(&tmp.0, Split::Train)?
            .collect::<io::Result<Vec<_>>>()?;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].text, expected);
        assert_eq!(rows[0].label, kind.classes());
    }
    tmp.write("test.csv", b"1,title,body\n4,title,\"unterminated");
    let mut iter = AgNews.open(&tmp.0, Split::Test)?;
    assert_eq!(iter.next().unwrap()?.label, 1);
    assert!(iter.next().unwrap().is_err());
    assert!(iter.next().is_none());
    for bad in [
        &b"5,title,body"[..],
        b"0,t,b",
        b"x,t,b",
        b"1,only",
        b"1,t,\xff",
        b"1,\"title\"x,body",
        b"",
    ] {
        tmp.write("odd.name", bad);
        let mut records = AgNews.open_file(tmp.0.join("odd.name"))?;
        if bad.is_empty() {
            assert!(records.next().is_none());
        } else {
            assert!(records.next().unwrap().is_err());
        }
    }
    Ok(())
}

#[test]
fn language_model_and_review_loaders() -> io::Result<()> {
    let t = Temp::new();
    t.write("ptb.valid.txt", b"  hello  \n\n next ");
    assert_eq!(
        LanguageModel::PennTreebank
            .open(&t.0, CorpusSplit::Valid)?
            .collect::<io::Result<Vec<_>>>()?,
        ["hello", "", "next"]
    );
    t.write("wiki.test.tokens", b"\n padded line \n last ");
    for wiki in [LanguageModel::WikiText2, LanguageModel::WikiText103] {
        assert_eq!(
            wiki.open(&t.0, CorpusSplit::Test)?
                .collect::<io::Result<Vec<_>>>()?,
            ["\n", " padded line \n", " last "]
        );
    }
    t.write("train/pos/0_10.txt", b"liked it");
    t.write("train/neg/1_1.txt", b"bad<br />film");
    t.write("train/unsup/0_0.txt", b"ignore");
    let reviews = text::imdb(&t.0, Split::Train)?.collect::<io::Result<Vec<_>>>()?;
    assert_eq!(
        reviews
            .iter()
            .map(|r| (r.label, r.text.as_str()))
            .collect::<Vec<_>>(),
        [(1, "bad<br />film"), (2, "liked it")]
    );
    Ok(())
}

#[test]
fn tagging_and_translation_preserve_alignment() -> io::Result<()> {
    let t = Temp::new();
    t.write(
        "en-ud-tag.v2.dev.txt",
        b"\r\nA\tDET\tDT\r\ncat\tNOUN\tNN\r\n\r\nRuns\tVERB\tVB",
    );
    let sentences = text::udpos(&t.0, CorpusSplit::Valid)?.collect::<io::Result<Vec<_>>>()?;
    assert_eq!(sentences.len(), 2);
    assert_eq!(sentences[0][1], ["cat", "NOUN", "NN"]);
    t.write("train.txt", b"Dog NN B-NP\nran VBD B-VP\n\ninvalid line");
    let mut tags = text::conll2000_chunking(&t.0, Split::Train)?;
    assert_eq!(tags.next().unwrap()?[1], ["ran", "VBD", "B-VP"]);
    assert!(tags.next().unwrap().is_err());
    t.write("val.en", b"A cat.\nAnother.");
    t.write("val.de", "Eine Katze.\nNoch eine.".as_bytes());
    let pairs = text::multi30k(&t.0, CorpusSplit::Valid, Multi30kSource::German)?
        .collect::<io::Result<Vec<_>>>()?;
    assert_eq!(pairs[0], ("Eine Katze.".into(), "A cat.".into()));
    t.write("val.en", b"A cat.");
    let mut uneven = text::multi30k(&t.0, CorpusSplit::Valid, Multi30kSource::English)?;
    assert_eq!(uneven.next().unwrap()?.0, "A cat.");
    assert!(uneven.next().unwrap().is_err());
    assert!(uneven.next().is_none());
    Ok(())
}
