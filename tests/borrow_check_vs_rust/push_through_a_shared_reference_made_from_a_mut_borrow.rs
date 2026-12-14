// The Rust twin of push_through_a_shared_reference_made_from_a_mut_borrow.vx.
fn main() {
    let mut test: Vec<i64> = Vec::new();
    let rofl: &Vec<i64> = &mut test;
    rofl.push(1);
}
