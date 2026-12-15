// The Rust twin of return_a_closure_that_pushes_to_a_local_vector.vx.
fn foo<'a>(_x: &'a i32) -> Box<dyn FnMut() + 'a> {
    let mut books = vec![1i64];
    Box::new(|| books.push(4))
}

fn main() {
    let a = 1;
    let mut f = foo(&a);
    f();
}
