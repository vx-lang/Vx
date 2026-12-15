// The Rust twin of nested_closures_read_a_vector.vx.
fn main() {
    let x: Vec<i64> = Vec::new();
    let outer = || {
        let inner = || x.len();
        inner()
    };
    println!("{} {}", outer(), x.len());
}
