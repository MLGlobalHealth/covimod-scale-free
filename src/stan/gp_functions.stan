
vector gp_exp_quad_f(array[] real x, vector z, real sigma, real l) {
  int A = size(x);
  matrix[A, A] gp_cov = add_diag(gp_exp_quad_cov(x, sigma, l), 1e-9);
  return cholesky_decompose(gp_cov) * z;
}


vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}

// vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
//   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
// }

// vector diagSPD_Matern52(real alpha, real rho, real L, int M) {
//   return 2*alpha * sqrt(4.0/3) * (sqrt(5)/rho)^2.5 * inv((sqrt(5)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2)^1.5;
// }


matrix PHI(int A, int M, real L, vector x) {
  matrix[A, M] PHI_m;
  PHI_m = 1/sqrt(L) * sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)));
  return PHI_m;
}

vector hsgp_exp_quad_f(int A, vector z, real alpha, real rho, matrix PHI_m, real L, int M) {
  vector[M] diagSPD = diagSPD_EQ(alpha, rho, L, M);
  vector[A] f = PHI_m * (diagSPD .* z);
  return f;
}

// vector hsgp_matern32_f(int A, vector z, real alpha, real rho, matrix PHI_m, real L, int M) {
//   vector[M] diagSPD = diagSPD_Matern32(alpha, rho, L, M);
//   vector[A] f = PHI_m * (diagSPD .* z);
//   return f;
// }

// vector hsgp_matern52_f(int A, vector z, real alpha, real rho, matrix PHI_m, real L, int M) {
//   vector[M] diagSPD = diagSPD_Matern52(alpha, rho, L, M);
//   vector[A] f = PHI_m * (diagSPD .* z);
//   return f;
// }




