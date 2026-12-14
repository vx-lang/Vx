// The Rust twin of move_a_field_out_while_the_struct_is_borrowed.vx.
struct S {
    x: Vec<i64>,
}

fn main() {
    let a = S { x: Vec::new() };
    let pb = &a;
    let ax = a.x;
    println!("{} {}", ax.len(), pb.x.len());
}
