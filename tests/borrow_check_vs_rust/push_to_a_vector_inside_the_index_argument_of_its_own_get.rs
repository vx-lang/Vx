// The Rust twin of push_to_a_vector_inside_the_index_argument_of_its_own_get.vx.
fn main() {
    let mut v: Vec<i64> = Vec::new();
    v.push(0);
    v.push(1);
    let n = v.get(if true {
        v.push(2);
        0
    } else {
        0
    });
    println!("{:?}", n);
}
