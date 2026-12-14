// The Rust twin of call_a_write_method_on_an_element_of_a_vector_without_mut.vx.
struct Text {
    len: i64,
}

impl Text {
    fn grow(&mut self, k: i64) {
        self.len = self.len + k;
    }
}

fn make() -> Vec<Text> {
    let mut v = Vec::new();
    v.push(Text { len: 7 });
    v.push(Text { len: 8 });
    v
}

fn main() {
    let v = make();
    v[1].grow(4);
}
