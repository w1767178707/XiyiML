use std::collections::BTreeMap;

/// Reference rows are `name|v1,v2,...`. An empty payload is a zero-length tensor.
pub(super) fn parse(text: &str) -> BTreeMap<&str, Vec<f64>> {
    text.lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let (name, data) = line.split_once('|').expect("missing fixture separator");
            let values = data
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| {
                    s.parse()
                        .unwrap_or_else(|_| panic!("invalid number {s:?} in {name}"))
                })
                .collect();
            (name, values)
        })
        .collect()
}
