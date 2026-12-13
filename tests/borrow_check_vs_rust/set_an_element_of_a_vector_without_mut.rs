// The Rust twin of set_an_element_of_a_vector_without_mut.vx.
fn make() -> Vec<i64> {
    let mut v = Vec::new();
    v.push(1);
    v.push(2);
    v
}

fn main() {
    let v = make();
    v[1] = 4;
}
