use super::*;

impl Tensor {
    pub fn maximum(&self, other: &Self) -> Result<Self> {
        self.elementwise_extremum(other, true)
    }

    pub fn minimum(&self, other: &Self) -> Result<Self> {
        self.elementwise_extremum(other, false)
    }

    fn elementwise_extremum(&self, other: &Self, maximum: bool) -> Result<Self> {
        let dtype = self.dtype().promote(other.dtype());
        if !dtype.is_floating() {
            let take_left = if maximum {
                self.ge(other)?
            } else {
                self.le(other)?
            };
            return Self::where_cond(&take_left, self, other);
        }
        let a = self.to_dtype(dtype)?;
        let b = other.to_dtype(dtype)?;
        let shape = broadcast_shape(&a.shape(), &b.shape())?;
        let count = logical_len(&shape);
        let am = BinaryIndices::new(&shape, &a.shape(), count);
        let bm = BinaryIndices::new(&shape, &b.shape(), count);
        let av = a.data();
        let bv = b.data();
        let grad = is_grad_enabled() && (a.requires_grad() || b.requires_grad());
        let mut values = Vec::with_capacity(count);
        let mut wa = Vec::with_capacity(if grad { count } else { 0 });
        let mut wb = Vec::with_capacity(wa.capacity());
        for p in 0..count {
            let (x, y) = (av[am.at(p)], bv[bm.at(p)]);
            let (out, left, right) = if x.is_nan() || y.is_nan() {
                (f64::NAN, 1.0, 1.0)
            } else if x == y {
                (x, 0.5, 0.5)
            } else if (x > y) == maximum {
                (x, 1.0, 0.0)
            } else {
                (y, 0.0, 1.0)
            };
            values.push(out);
            if grad {
                wa.push(left);
                wb.push(right);
            }
        }
        if !grad {
            return Self::new_with_dtype(values, shape, dtype);
        }
        let a_shape = a.shape();
        let b_shape = b.shape();
        let backward_shape = shape.clone();
        let wa = std::rc::Rc::new(wa);
        let wb = std::rc::Rc::new(wb);
        let (left, right) = (wa.clone(), wb.clone());
        let (na, nb) = (av.len(), bv.len());
        Self::operation_with_dtype(values, shape, dtype, vec![a, b], move |g| {
            let (mut da, mut db) = (vec![0.; na], vec![0.; nb]);
            for (p, &grad) in g.iter().enumerate() {
                if left[p] != 0. {
                    da[am.at(p)] += grad * left[p];
                }
                if right[p] != 0. {
                    db[bm.at(p)] += grad * right[p];
                }
            }
            Ok(vec![da, db])
        })
        .map(|out| {
            out.with_graph_backward(move |g| {
                let apply = |weights: &[f64], parent: &[usize]| -> Result<Tensor> {
                    let mask =
                        Tensor::new_with_dtype(weights.to_vec(), backward_shape.clone(), dtype)?;
                    let zero = mask.zeros_like()?;
                    Tensor::where_cond(&mask.eq_tensor(&zero)?, &zero, &g.mul(&mask)?)?
                        .unbroadcast(parent)
                };
                Ok(vec![apply(&wa, &a_shape)?, apply(&wb, &b_shape)?])
            })
        })
    }
}
