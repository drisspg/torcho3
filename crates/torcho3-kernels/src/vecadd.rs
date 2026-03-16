pub fn vecadd(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(x, y)| x + y).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vecadd_basic() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        assert_eq!(vecadd(&a, &b), vec![5.0, 7.0, 9.0]);
    }

    #[test]
    fn test_vecadd_empty() {
        let result = vecadd(&[], &[]);
        assert!(result.is_empty());
    }
}
