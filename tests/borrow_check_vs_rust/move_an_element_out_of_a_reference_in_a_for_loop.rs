// The Rust twin of move_an_element_out_of_a_reference_in_a_for_loop.vx.
struct B {
    n: Vec<i64>,
}

fn main() {
    let mut v: Vec<B> = Vec::new();
    v.push(B { n: Vec::new() });
    for a in v.iter() {
        let b = *a;
        println!("{}", b.n.len());
    }
}
