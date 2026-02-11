//
functions {
  #include ../../../src/stan/logistic_functions.stan
}
data {
  int<lower=0> N;
  int<lower=0> A;
  int<lower=0> B;
  int<lower=0> Rep;
  int<lower=0> Sex;
  int<lower=0> Age;
  int<lower=0> HH;
  int<lower=0> Weekend;
  int<lower=0> Job;
  int<lower=0> Symp;
  int<lower=0> Mask;
  int<lower=0> Cor;
  int<lower=0> Prob;
  int<lower=0> Gov;

  array[N] int<lower=0,upper=1> z;
  matrix[N,A] X;
  matrix[N,B] Y;

  int<lower=0> p0;
  int<lower=0> nu1;
  int<lower=0> nu2;
  int<lower=0> nu3;
  real<lower=0> s_square;
  real<lower=0> tilde_sigma;
}
transformed data {
  int P = B;
  real tau_0 = (p0*tilde_sigma) / ((P-p0)*sqrt(N));
}
parameters {
  real beta_0;

  real<lower=0> sigma_alpha;

  vector[Rep-1] z_repeat;
  vector[Sex-1] z_sex;
  vector[Age-1] z_age;

  vector[HH-1] z_hhsize;
  vector[Weekend-1] z_weekday;
  vector[Job-1] z_job;
  vector[Symp-1] z_symp;
  vector[Mask-1] z_mask;
  vector[Cor-1] z_cor;
  vector[Prob-1] z_prob;
  vector[Gov-1] z_gov;

  vector<lower=0>[HH] lambda_hhsize;
  vector<lower=0>[Weekend] lambda_weekday;
  vector<lower=0>[Job] lambda_job;
  vector<lower=0>[Symp] lambda_symp;
  vector<lower=0>[Mask] lambda_mask;
  vector<lower=0>[Cor] lambda_cor;
  vector<lower=0>[Prob] lambda_prob;
  vector<lower=0>[Gov] lambda_gov;

  real<lower=0> tau;
  real<lower=0> c_sqr;
}
transformed parameters {

    vector[Rep] coef_repeat = sum_zero_std_normal(z_repeat) * sigma_alpha;
    vector[Sex] coef_sex    = sum_zero_std_normal(z_sex)    * sigma_alpha;
    vector[Age] coef_age    = sum_zero_std_normal(z_age)    * sigma_alpha;
  vector[A] coef_alpha = append_row_reduced(coef_repeat, coef_sex, coef_age);
  vector[A-3] z_alpha = append_row_reduced(z_repeat, z_sex, z_age);

    vector[HH]      coef_hhsize  = sum_zero_RHS(z_hhsize,  lambda_hhsize,  tau, c_sqr);
    vector[Weekend] coef_weekday = sum_zero_RHS(z_weekday, lambda_weekday, tau, c_sqr);
    vector[Job]     coef_job     = sum_zero_RHS(z_job,     lambda_job,     tau, c_sqr);
    vector[Symp]    coef_symp    = sum_zero_RHS(z_symp,    lambda_symp,    tau, c_sqr);
    vector[Mask]    coef_mask    = sum_zero_RHS(z_mask,    lambda_mask,    tau, c_sqr);
    vector[Cor]     coef_cor     = sum_zero_RHS(z_cor,     lambda_cor,     tau, c_sqr);
    vector[Prob]    coef_prob    = sum_zero_RHS(z_prob,    lambda_prob,    tau, c_sqr);
    vector[Gov]     coef_gov     = sum_zero_RHS(z_gov,     lambda_gov,     tau, c_sqr);
  vector[B] coef_beta = append_row_reduced(coef_hhsize, coef_weekday, coef_job, coef_symp, coef_mask, coef_cor, coef_prob, coef_gov);
  vector[B] lambda_beta = append_row_reduced(lambda_hhsize, lambda_weekday, lambda_job, lambda_symp, lambda_mask, lambda_cor, lambda_prob, lambda_gov);
  vector[B-8] z_beta = append_row_reduced(z_hhsize, z_weekday, z_job, z_symp, z_mask, z_cor, z_prob, z_gov);
}
model {
  beta_0 ~ normal(0, 10);

  z_alpha ~ std_normal();
  sigma_alpha ~ cauchy(0, 1);

  z_beta ~ std_normal();
  lambda_beta ~ student_t(nu1, 0, 1);
  c_sqr ~ inv_gamma(nu2/2.0, nu2 * s_square / 2.0);
  tau ~ student_t(nu3, 0, tau_0);

  target += bernoulli_logit_lpmf(z | beta_0 + X * coef_alpha + Y * coef_beta);
}
generated quantities {
  vector[N] log_lik;
  // array[N] int z_hat;
  // vector[N] pred_prob;
  {
    vector[N] eta = beta_0 + X * coef_alpha + Y * coef_beta;
    for (i in 1:N) {
      log_lik[i] = bernoulli_logit_lpmf(z[i] | eta[i]);
    }
    // z_hat = bernoulli_logit_rng(eta);
    // pred_prob = inv_logit(eta);
  }

  vector[A+B] coef_all = append_row(coef_alpha, coef_beta);
  vector[A+B] log_odds = coef_all + beta_0;
  vector[A+B] pi_all = inv_logit(log_odds);
  real pi_baseline = inv_logit(beta_0);
  vector[A+B] rr_all = pi_all / pi_baseline;

}




