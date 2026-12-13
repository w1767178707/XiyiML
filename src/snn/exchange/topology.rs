use super::*;

fn back_edges(
    nodes: &[(String, NirNode)],
    inputs: &[usize],
    outgoing: &[Vec<usize>],
) -> Result<BTreeSet<(usize, usize)>> {
    let mut targets = outgoing.to_vec();
    for edges in &mut targets {
        edges.sort_unstable_by_key(|&i| &nodes[i].0);
    }
    let mut color = vec![0; nodes.len()];
    let mut cuts = BTreeSet::new();
    for &start in inputs {
        let mut stack = vec![(start, 0)];
        color[start] = 1;
        while let Some((u, cursor)) = stack.last_mut() {
            let i = *u;
            if let Some(&j) = targets[i].get(*cursor) {
                *cursor += 1;
                match color[j] {
                    0 => {
                        color[j] = 1;
                        stack.push((j, 0));
                    }
                    1 => {
                        cuts.insert((i, j));
                    }
                    _ => {}
                }
            } else {
                color[i] = 2;
                stack.pop();
            }
        }
    }
    if color.contains(&0) {
        return Err(invalid());
    }
    Ok(cuts)
}

impl NirGraph {
    pub(super) fn compile(
        nodes: Vec<(String, NirNode)>,
        edges: Vec<(String, String)>,
        dt: f64,
        allow_feedback: bool,
    ) -> Result<Self> {
        let n = nodes.len();
        if !dt.is_finite()
            || dt <= 0.
            || !(1. / dt).is_finite()
            || !(2..=8192).contains(&n)
            || edges.len() > 65536
        {
            return Err(invalid());
        }
        let mut ids = BTreeMap::new();
        let mut incoming = vec![Vec::new(); n];
        let mut outgoing = vec![Vec::new(); n];
        let mut size = n;
        let mut depth = 0;
        for (i, (name, _)) in nodes.iter().enumerate() {
            if name.is_empty()
                || name.len() > 1024
                || name.contains(['/', '\0'])
                || name == "."
                || name == ".."
                || ids.insert(name.as_str(), i).is_some()
            {
                return Err(invalid());
            }
        }
        for (name, node) in &nodes {
            if let NirNode::Graph(child) = node {
                if child.inputs.len() != 1 || child.outputs.len() != 1 {
                    return Err(Error::Format(format!(
                        "NIR 1.0 edges cannot select a port on subgraph {name}"
                    )));
                }
                if child.dt() != dt {
                    return Err(Error::Format(format!(
                        "NIR subgraph {name} must share its parent's dt"
                    )));
                }
                let prefix = format!("{name}.");
                if ids
                    .range(prefix.as_str()..)
                    .next()
                    .is_some_and(|(next, _)| next.starts_with(&prefix))
                {
                    return Err(Error::Format(format!("ambiguous NIR path under {name}")));
                }
                depth = depth.max(child.depth + 1);
                size += child.size;
                if depth > MAX_NESTING || size > 8192 {
                    return Err(Error::Format(
                        "NIR graph nesting or total node limit exceeded".into(),
                    ));
                }
            }
        }
        let mut seen = BTreeSet::new();
        for (a, b) in &edges {
            let i = *ids.get(a.as_str()).ok_or_else(invalid)?;
            let j = *ids.get(b.as_str()).ok_or_else(invalid)?;
            if !seen.insert((i, j)) {
                return Err(invalid());
            }
            outgoing[i].push(j);
            incoming[j].push(i);
        }
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        for &i in ids.values() {
            if incoming[i].is_empty() != matches!(&nodes[i].1, NirNode::Input(_))
                || outgoing[i].is_empty() != matches!(&nodes[i].1, NirNode::Output(_))
            {
                return Err(invalid());
            }
            if incoming[i].is_empty() {
                inputs.push(i);
            }
            if outgoing[i].is_empty() {
                outputs.push(i);
            }
        }
        if inputs.is_empty() || outputs.is_empty() {
            return Err(invalid());
        }
        let cuts = if allow_feedback {
            let mut live = vec![false; n];
            let mut pending = outputs.clone();
            while let Some(i) = pending.pop() {
                if !live[i] {
                    live[i] = true;
                    pending.extend(&incoming[i]);
                }
            }
            if live.contains(&false) {
                return Err(invalid());
            }
            back_edges(&nodes, &inputs, &outgoing)?
        } else {
            BTreeSet::new()
        };
        let mut delayed = vec![Vec::new(); n];
        for &(i, j) in &cuts {
            delayed[j].push(i);
        }
        let mut degrees = incoming
            .iter()
            .zip(&delayed)
            .map(|(from, d)| from.len() - d.len())
            .collect::<Vec<_>>();
        let mut ready = VecDeque::from(inputs.clone());
        let mut slots = vec![0; n];
        let mut steps: Vec<Step> = Vec::with_capacity(n);
        let mut pending = nodes.into_iter().map(Some).collect::<Vec<_>>();
        while let Some(i) = ready.pop_front() {
            let (name, node) = pending[i].take().ok_or_else(invalid)?;
            let from = incoming[i]
                .iter()
                .filter(|&&k| !cuts.contains(&(k, i)))
                .map(|&k| slots[k])
                .collect::<Vec<_>>();
            let input = from.first().map_or(&[][..], |&k| steps[k].shape.as_slice());
            if from.iter().any(|&k| steps[k].shape != input) {
                return Err(invalid());
            }
            let shape = node.output_shape(input)?;
            let slot = steps.len();
            slots[i] = slot;
            for &k in &from {
                steps[k].last = slot;
            }
            steps.push(Step {
                name,
                node,
                from,
                shape,
                last: slot,
                remember: false,
                delayed: vec![],
            });
            for &j in &outgoing[i] {
                if cuts.contains(&(i, j)) {
                    continue;
                }
                degrees[j] -= 1;
                if degrees[j] == 0 {
                    ready.push_back(j);
                }
            }
        }
        if steps.len() != n {
            return Err(invalid());
        }
        for &(a, b) in &cuts {
            let (i, j) = (slots[a], slots[b]);
            let first = *steps[j].from.first().ok_or_else(invalid)?;
            if steps[first].shape != steps[i].shape {
                return Err(invalid());
            }
            steps[i].remember = true;
            steps[j].delayed.push(i);
        }
        Ok(Self {
            steps,
            dt,
            depth,
            size,
            recurrent: !cuts.is_empty(),
            inputs: inputs.iter().map(|&i| slots[i]).collect(),
            outputs: outputs.iter().map(|&i| slots[i]).collect(),
        })
    }
}
