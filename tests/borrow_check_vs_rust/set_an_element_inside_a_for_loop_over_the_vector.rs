// The Rust twin of set_an_element_inside_a_for_loop_over_the_vector.vx.
fn main() {
    let mut v: Vec<i64> = Vec::new();
    v.push(1);
    v.push(2);
    for _x in v.iter() {
        v[1] = 5;
    }
}
