// The Rust twin of assign_to_a_parameter_without_mut.vx.
fn foo(x: u32) -> u32 {
    x = 4;
    x
}

fn main() {
    println!("{}", foo(1));
}
