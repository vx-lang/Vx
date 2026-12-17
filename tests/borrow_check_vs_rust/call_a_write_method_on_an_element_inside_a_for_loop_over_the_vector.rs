// The Rust twin of call_a_write_method_on_an_element_inside_a_for_loop_over_the_vector.vx.
struct Text {
    len: i64,
}

impl Text {
    fn grow(&mut self, k: i64) {
        self.len = self.len + k;
    }
}

fn main() {
    let mut v: Vec<Text> = Vec::new();
    v.push(Text { len: 7 });
    v.push(Text { len: 8 });
    for x in v.iter() {
        v[1].grow(x.len);
    }
}
