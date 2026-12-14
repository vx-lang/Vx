// The Rust twin of move_a_tuple_after_moving_its_first_field.vx.
fn take(v: Vec<i64>) -> usize {
    v.len()
}

fn take_pair(p: (Vec<i64>, i64)) -> i64 {
    p.1
}

fn main() {
    let x: (Vec<i64>, i64) = (Vec::new(), 1);
    let a = take(x.0);
    let b = take_pair(x);
    println!("{} {}", a, b);
}
