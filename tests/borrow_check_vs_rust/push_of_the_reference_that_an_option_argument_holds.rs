// The Rust twin of push_of_the_reference_that_an_option_argument_holds.vx.
fn get_opt<'a>(o: Option<&'a i64>) -> &'a i64 {
    match o {
        Some(r) => {
            return r;
        }
        None => {
            panic!("none");
        }
    }
}

fn main() {
    let mut x = 1i64;
    let mut v = Vec::<&i64>::new();
    v.push(get_opt(Some(&x)));
    x = 2i64;
    println!("{}", v.len());
}
