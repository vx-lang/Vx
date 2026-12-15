// The Rust twin of clear_a_vector_through_a_shared_reference_that_a_method_returns.vx.
struct Client {
    inner: Vec<i64>,
}

impl Client {
    fn get_inner_ref(&self) -> &Vec<i64> {
        &self.inner
    }
}

fn main() {
    let client = Client { inner: Vec::new() };
    let inner = client.get_inner_ref();
    inner.clear();
}
