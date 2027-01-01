// The Rust twin of push_of_a_call_that_stores_an_argument_into_its_returned_struct.vx.
struct W<'a> {
    p: &'a i64,
}

fn keep2<'a, 'b>(w: &'b mut W<'a>, v: &'a i64) -> &'b mut W<'a> {
    w.p = v;
    w
}

fn get_pm<'a>(w: &mut W<'a>) -> &'a i64 {
    w.p
}

fn bump(m: &mut i64) {
    *m = *m + 1;
}

pub fn check() -> usize {
    let z = 1i64;
    let mut y = 2i64;
    let mut w4: Vec<&i64> = Vec::new();
    w4.push(get_pm(keep2(&mut W { p: &z }, &y)));
    bump(&mut y);
    w4.len()
}
