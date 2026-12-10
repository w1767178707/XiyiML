use std::process::Command;

#[test]
fn cli_lists_the_same_catalog_as_the_library_and_filters_by_domain() {
    let cli = env!("CARGO_BIN_EXE_xiyiml");
    let table = xiyiml::datasets::PYTORCH_CATALOG_TSV;
    for domain in [None, Some("vision"), Some("audio"), Some("text")] {
        let output = Command::new(cli)
            .arg("datasets")
            .args(domain)
            .output()
            .unwrap();
        assert!(output.status.success());
        let expected: Vec<_> = table
            .lines()
            .enumerate()
            .filter(|(i, line)| *i == 0 || domain.is_none() || line.split('\t').next() == domain)
            .map(|(_, line)| line)
            .collect();
        assert_eq!(
            String::from_utf8(output.stdout)
                .unwrap()
                .lines()
                .collect::<Vec<_>>(),
            expected
        );
        assert!(expected.len() > 1);
    }
    assert!(
        !Command::new(cli)
            .args(["datasets", "unknown"])
            .output()
            .unwrap()
            .status
            .success()
    );
}
