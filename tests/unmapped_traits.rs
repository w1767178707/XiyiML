use std::fmt::Debug;
use std::io::Write;
use std::sync::{Mutex, OnceLock};

fn check_default<T: Default + Debug>(_: &T) {
    let first = T::default();
    let second = T::default();
    assert_eq!(format!("{first:?}"), format!("{second:?}"));
}

fn record(path: &str, methods: &[&str]) {
    static TRACE: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();
    let trace = TRACE.get_or_init(|| {
        std::env::var_os("XIYIML_API_TRACE").map(|path| {
            Mutex::new(std::fs::File::create_new(path).expect("create a fresh public API trace"))
        })
    });
    if let Some(trace) = trace {
        let mut file = trace.lock().unwrap();
        let thread = std::thread::current();
        for m in methods {
            writeln!(
                file,
                "{path}::{m}\t{}",
                thread.name().expect("named Rust test")
            )
            .unwrap();
        }
    }
}

macro_rules! exercise {
    (fmt, $v:expr) => {
        assert!(!format!("{:?}", $v).is_empty())
    };
    (clone, $v:expr) => {{
        let cloned = Clone::clone($v);
        assert_eq!(format!("{cloned:?}"), format!("{:?}", $v));
    }};
    (eq, $v:expr) => {
        assert!(PartialEq::eq($v, $v))
    };
    (default, $v:expr) => {
        crate::check_default($v)
    };
    (cmp, $v:expr) => {
        assert_eq!(Ord::cmp($v, $v), std::cmp::Ordering::Equal)
    };
    (partial_cmp, $v:expr) => {
        assert_eq!(
            PartialOrd::partial_cmp($v, $v),
            Some(std::cmp::Ordering::Equal)
        )
    };
}

macro_rules! check {
    ($ty:path $(=> < $($arg:tt),+ >)?, $value:expr, $($m:ident),+ $(,)?) => {{
        use $ty as CheckedType;
        let value: &CheckedType $(< $($arg),+ >)? = &$value;
        $(exercise!($m, value);)+
        crate::record(stringify!($ty), &[$(stringify!($m)),+]);
    }};
}

#[path = "api_contract_cases/values_core.rs"]
mod core_values;
#[path = "api_contract_cases/values_nn.rs"]
mod nn_values;

#[path = "api_contract_cases/values_external.rs"]
mod external_values;
#[path = "api_contract_cases/values_workflows.rs"]
mod workflows;
