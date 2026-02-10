vector append_row_reduced(vector a, vector b, vector c) {
  return append_row(a, append_row(b, c));
}
vector append_row_reduced(vector a, vector b, vector c, vector d) {
  return append_row(a, append_row(b, append_row(c, d)));
}
vector append_row_reduced(vector a, vector b, vector c, vector d, vector e) {
  return append_row(a, append_row(b, append_row(c, append_row(d, e))));
}
vector append_row_reduced(vector a, vector b, vector c, vector d, vector e, vector f) {
  return append_row(a, append_row(b, append_row(c, append_row(d, append_row(e, f)))));
}
vector append_row_reduced(vector a, vector b, vector c, vector d, vector e, vector f, vector g) {
  return append_row(a, append_row(b, append_row(c, append_row(d, append_row(e, append_row(f, g))))));
}
vector append_row_reduced(vector a, vector b, vector c, vector d, vector e, vector f, vector g, vector h) {
  return append_row(a, append_row(b, append_row(c, append_row(d, append_row(e, append_row(f, append_row(g, h)))))));
}
vector append_row_reduced(vector a, vector b, vector c, vector d, vector e, vector f, vector g, vector h, vector i) {
  return append_row(a, append_row(b, append_row(c, append_row(d, append_row(e, append_row(f, append_row(g, append_row(h, i))))))));
}
vector append_row_reduced(vector a, vector b, vector c, vector d, vector e, vector f, vector g, vector h, vector i, vector j) {
  return append_row(a, append_row(b, append_row(c, append_row(d, append_row(e, append_row(f, append_row(g, append_row(h, append_row(i, j)))))))));
}
vector append_row_reduced(vector a, vector b, vector c, vector d, vector e, vector f, vector g, vector h, vector i, vector j, vector k) {
  return append_row(a, append_row(b, append_row(c, append_row(d, append_row(e, append_row(f, append_row(g, append_row(h, append_row(i, append_row(j, k))))))))));
}
vector append_row_reduced(vector a, vector b, vector c, vector d, vector e, vector f, vector g, vector h, vector i, vector j, vector k, vector l) {
  return append_row(a, append_row(b, append_row(c, append_row(d, append_row(e, append_row(f, append_row(g, append_row(h, append_row(i, append_row(j, append_row(k, l)))))))))));
}

matrix qr_expand(int N) {
  matrix [N,N-1] A;
  A[1:N-1,:] = diag_matrix(ones_vector(N-1));
  A[N,:] = -ones_row_vector(N-1);
  matrix [N,N-1] A_qr = qr_thin_Q(A);
  return A_qr;
}

vector qr_expand_sigma(array[] int array_N) {
  int n = size(array_N);
  int length = sum(array_N);
  vector[n] sigma_N;
  for (i in 1:n) {
    sigma_N[i] = inv_sqrt(1 - inv(array_N[i]));
  }
  vector[length] sigmas_N;
  int index = 1;
  for (i in 1:n) {
    for (j in 1:array_N[i]) {
      sigmas_N[index] = sigma_N[i];
      index += 1;
    }
  }
  return sigmas_N;
}


vector sum_zero_std_normal(vector z) {
  int n = rows(z) + 1;
  vector[n] ones = ones_vector(n);
  matrix[n, n] In = identity_matrix(n);
  matrix[n, n] P = In - 1./(n*1.) * ones * ones';
  P = P * (n / (n-1.0));
  matrix[n, n-1] M = qr_expand(n);
  matrix[n-1, n-1] S = M' * P * M;
  matrix[n-1, n-1] L = cholesky_decompose(S);
  return M * (L * z);
}


vector sum_zero_RHS(vector z, vector lambda, real tau, real c_sqr) {
  int n = size(lambda);
  real adj_factor = n / (n - 1.0);
  vector[n] tilde_lambda_sqr = c_sqr * square(lambda) .*  inv(c_sqr + square(tau) * square(lambda));
  matrix[n,n] D = diag_matrix(adj_factor * tilde_lambda_sqr);
  vector[n] one = rep_vector(1.0, n);
  matrix[n,n] D_constrained = D - D * one * one' * D / trace(D);
  matrix[n, n-1] Q = qr_expand(n);
  matrix[n-1,n-1] S = Q' * D_constrained * Q;
  matrix[n-1,n-1] L = cholesky_decompose(S);
  vector[n-1] coef_low = L * z; // Sample from N(0, S)
  vector[n] coef = Q * coef_low; // Sample from N(0, D_constrained)
  coef = coef * tau; // Scale by tau to get the desired variance
  return coef;
}

