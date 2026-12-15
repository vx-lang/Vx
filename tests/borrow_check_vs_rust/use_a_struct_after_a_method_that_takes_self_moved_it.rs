// The Rust twin of use_a_struct_after_a_method_that_takes_self_moved_it.vx.
struct Mine {
    test: i64,
    other: i64,
}

impl Mine {
    fn renamed(self) -> Mine {
        Mine { test: 2, other: self.other }
    }
}

fn main() {
    let start = Mine { test: 1, other: 0 };
    let end = start.renamed();
    println!("{} {}", end.test, start.test);
}
