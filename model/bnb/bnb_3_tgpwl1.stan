//
functions {
  #include ../../../src/stan/bnb_functions.stan
  #include ../../../src/stan/gp_functions.stan
}
data {
  int<lower=1> N;  // Number of observations
  int<lower=1> A;  // Number of unique ages
  int<lower=1> G;  // Number of unique genders
  int<lower=1> W;  // Number of restriction phases
  int<lower=1> R;  // Number of repeat levels
  array[N] int<lower=0> y;
  array[N] int<lower=1,upper=A> age;
  array[N] int<lower=1,upper=G> gender;
  array[N] int<lower=1,upper=W> wave;
  array[N] int<lower=1,upper=R> rep;
  vector[A] age_std;
  vector[G*A] weight;
  matrix[A,G] weight_g;
  array[4,2] int<lower=0,upper=85> age_bounds;
  array[W] int<lower=0> y_max_vec;
  // int<lower=0, upper=1> include_beta_r;
  // HSGP parameters
  real<lower=0> C1;
  int<lower=0> M1;
}
transformed data {
  int y_max = max(y);
  int F = 1, M = 2; // gender indexes
  // Precompute HSGP basis functions
  real L = C1 * max(age_std);
  matrix[A,M1] PHI_m = PHI(A, M1, L, age_std);
}
parameters {
  real beta_0;
  real beta_F;
  vector[W-1] beta_w;
  real eta_0;
  real eta_F;
  vector[W-1] eta_w;
  real xi_0;
  real xi_F;
  vector[W-1] xi_w;
  // vector[include_beta_r ? 1 : 0]  beta_r;

  real<lower=0> gp_a_sigma;
  matrix<lower=0>[G,W] gp_a_l;
  array[G] matrix[M1,W] gp_a_z;

  real<lower=0> gp_s_a_sigma;
  matrix<lower=0>[G,W] gp_s_a_l;
  array[G] matrix[M1,W] gp_s_a_z;
  
  real<lower=0> gp_g_a_sigma;
  real<lower=0> gp_g_a_l;
  matrix[M1,W] gp_g_a_z;
}
transformed parameters {
  array[G] matrix<lower=0>[A,W] bnb_mu;
  array[G] matrix<lower=0>[A,W] bnb_sigma;
  array[G] matrix<lower=0>[A,W] bnb_gamma;
  {
    array[G] matrix[A,W] log_bnb_mu_star;
    array[G] matrix[A,W] gp_a_f;
    for (g in 1:G) {
      for (w in 1:W) {
        gp_a_f[g,:,w] = hsgp_exp_quad_f(A, gp_a_z[g,:,w], gp_a_sigma, gp_a_l[g,w], PHI_m, L, M1);
      }
    }
    log_bnb_mu_star[M] = beta_0 + gp_a_f[M] + rep_matrix(append_col(0, to_row_vector(beta_w)), A);
    log_bnb_mu_star[F] = beta_0 + beta_F + gp_a_f[F] + rep_matrix(append_col(0, to_row_vector(beta_w)), A);

    array[G] matrix[A,W] log_bnb_sigma;
    array[G] matrix[A,W] gp_s_a_f;
    for (g in 1:G) {
      for (w in 1:W) {
        gp_s_a_f[g,:,w] = hsgp_exp_quad_f(A, gp_s_a_z[g,:,w], gp_s_a_sigma, gp_s_a_l[g,w], PHI_m, L, M1);
      }
    }
    log_bnb_sigma[M] = eta_0 + gp_s_a_f[M] + rep_matrix(append_col(0, to_row_vector(eta_w)), A);
    log_bnb_sigma[F] = eta_0 + eta_F + gp_s_a_f[F] + rep_matrix(append_col(0, to_row_vector(eta_w)), A);

    array[G] matrix[A,W] log_bnb_gamma;
    matrix[A,W] gp_g_a_f;
    // for (g in 1:G) {
      for (w in 1:W) {
        gp_g_a_f[:,w] = hsgp_exp_quad_f(A, gp_g_a_z[:,w], gp_g_a_sigma, gp_g_a_l, PHI_m, L, M1);
      }
    // }
    log_bnb_gamma[M] = xi_0 + gp_g_a_f + rep_matrix(append_col(0, to_row_vector(xi_w)), A);
    log_bnb_gamma[F] = xi_0 + xi_F + gp_g_a_f + rep_matrix(append_col(0, to_row_vector(xi_w)), A);

    for (g in 1:G) {
      bnb_mu[g] = exp(log_bnb_mu_star[g] + log_bnb_sigma[g]);
      bnb_sigma[g] = exp(log_bnb_sigma[g]);
      bnb_gamma[g] = exp(log_bnb_gamma[g]);
    }
  }
  
}
model {
  gp_a_sigma ~ cauchy(0, 1);
  to_vector(gp_a_l) ~ inv_gamma(5, 10);
  to_vector(gp_a_z[F]) ~ std_normal();
  to_vector(gp_a_z[M]) ~ std_normal();
  gp_s_a_sigma ~ cauchy(0, 1);
  to_vector(gp_s_a_l) ~ inv_gamma(5, 5);
  to_vector(gp_s_a_z[F]) ~ std_normal();
  to_vector(gp_s_a_z[M]) ~ std_normal();
  gp_g_a_sigma ~ cauchy(0, 1);
  gp_g_a_l ~ inv_gamma(5, 10);
  to_vector(gp_g_a_z) ~ std_normal();

  beta_0 ~ normal(0, sqrt(2));
  beta_F ~ normal(0, 1);
  beta_w ~ normal(0, 1);
  eta_0 ~ normal(0, sqrt(2));
  eta_F ~ normal(0, 1);
  eta_w ~ normal(0, 1);
  xi_0 ~ normal(0, sqrt(2));
  xi_F ~ normal(0, 1);
  xi_w ~ normal(0, 1);

  vector[N] N_bnb_mu;
  vector[N] N_bnb_sigma;
  vector[N] N_bnb_gamma;
  for (i in 1:N) {
    N_bnb_mu[i] = bnb_mu[gender[i], age[i], wave[i]];
    N_bnb_sigma[i] = bnb_sigma[gender[i], age[i], wave[i]];
    N_bnb_gamma[i] = bnb_gamma[gender[i], age[i], wave[i]];
  }

  target += cu_beta_neg_binomial_3_lpmf(y | N_bnb_mu, N_bnb_sigma, N_bnb_gamma);
}
generated quantities {

  int y_max_pad = y_max + 1000; // adjust for plot
  array[W] int y_max_vec_pad = {y_max_vec[1]+1000, y_max_vec[2]+1000, y_max_vec[3]+1000, y_max_vec[4], y_max_vec[5]};

  array[N] real log_lik;
  array[N] int y_rep; //80/20rule
  {
    vector[N] N_bnb_mu;
    vector[N] N_bnb_sigma;
    vector[N] N_bnb_gamma;
    for (i in 1:N) {
      N_bnb_mu[i] = bnb_mu[gender[i], age[i], wave[i]];
      N_bnb_sigma[i] = bnb_sigma[gender[i], age[i], wave[i]];
      N_bnb_gamma[i] = bnb_gamma[gender[i], age[i], wave[i]];
    }
    
    for (i in 1:N) {
      y_rep[i] = trunc_bnb_3_rng(N_bnb_mu[i], N_bnb_sigma[i], N_bnb_gamma[i], y_max_vec_pad[wave[i]]);
      log_lik[i] = beta_neg_binomial_3_lpmf(y[i] | N_bnb_mu[i], N_bnb_sigma[i], N_bnb_gamma[i]);
    }
  }

  array[G] matrix[A,W] bnb_exponent;
  bnb_exponent[F] = pow(bnb_sigma[F], -1) + 2;
  bnb_exponent[M] = pow(bnb_sigma[M], -1) + 2;



  // variance of truncated BNB
  array[G] matrix[A,W] bnb_mu_trunc;
  array[G] matrix[A,W] bnb_mu2_trunc;
  array[G] matrix[A,W] gc_trunc;
  for (g in 1:G) {
    for (a in 1:A) {
      for (w in 1:W) {
        bnb_mu_trunc[g,a,w] = trunc_bnb_3_mean(bnb_mu[g,a,w], bnb_sigma[g,a,w], bnb_gamma[g,a,w], y_max_vec[w]);
        bnb_mu2_trunc[g,a,w] = trunc_bnb_3_mean_square(bnb_mu[g,a,w], bnb_sigma[g,a,w], bnb_gamma[g,a,w], y_max_vec[w]);
      }
    }
    gc_trunc[g] = bnb_mu2_trunc[g] ./ bnb_mu_trunc[g];
  }
  vector[W] bnb_mu_trunc_w;
  vector[W] bnb_mu2_trunc_w;
  vector[W] gc_trunc_w;
  {
    matrix[A*G,W] bnb_mu_trunc_append = append_row(bnb_mu_trunc[M], bnb_mu_trunc[F]);
    matrix[A*G,W] bnb_mu2_trunc_append = append_row(bnb_mu2_trunc[M], bnb_mu2_trunc[F]);
    bnb_mu_trunc_w = bnb_mu_trunc_append' * weight;
    bnb_mu2_trunc_w = bnb_mu2_trunc_append' * weight;
    gc_trunc_w = bnb_mu2_trunc_w ./ bnb_mu_trunc_w;
  }



  // weighted quantities
  matrix[y_max+1,W] bnb_wpmf;
  matrix[y_max+1,W] bnb_wpmf_trunc; //synthetic network
  matrix[y_max+1,W] bnb_wccdf; //fig 1 d
  matrix[y_max+1,W] bnb_wccdf_trunc; //fig 1 d
  matrix[y_max+1,W] bnb_wccdfe_trunc; //80/20rule
  matrix[y_max+1,W] bnb_wfrac_trunc; //80/20rule
  {
    array[W] matrix[y_max+1,G*A] bnb_pmf;
    for (w in 1:W) {
      for (ga in 1:G*A) {
        int a = ((ga-1) % 86) + 1;
        int g = ga <= 86 ? 2 : 1; //weight M1 to F85. gender index {'Female':0, 'Male':1}
        bnb_pmf[w,:,ga] = bnb_3_pmf_vec_padding(bnb_mu[g,a,w], bnb_sigma[g,a,w], bnb_gamma[g,a,w], y_max_vec[w], y_max);
      }
    }
    for (w in 1:W) {
      // unnormalized weighted pmf
      bnb_wpmf[:,w] = bnb_pmf[w] * weight;
      bnb_wccdf[:,w] = 1 - cumulative_sum(bnb_wpmf[:,w]);
      bnb_wccdf[(y_max_vec[w]+2):(y_max+1),w] = rep_vector(0.0, y_max-y_max_vec[w]);
      // normalized weighted pmf
      bnb_wpmf_trunc[:,w] = normalize_by_col(bnb_pmf[w]) * weight;
      bnb_wccdf_trunc[:,w] = 1 - cumulative_sum(bnb_wpmf_trunc[:,w]);
      bnb_wccdf_trunc[(y_max_vec[w]+2):(y_max+1),w] = rep_vector(0.0, y_max-y_max_vec[w]);
      bnb_wccdfe_trunc[:,w] = reverse(cumulative_sum(reverse(bnb_wpmf_trunc[:,w])));
      vector[y_max+1] seq = linspaced_vector(y_max+1, 0, y_max);
      real mu_t = dot_product(seq, bnb_wpmf_trunc[:,w]);
      bnb_wfrac_trunc[:,w] = reverse(cumulative_sum(reverse( seq .* bnb_wpmf_trunc[:,w] ))) / mu_t;
    }
  }

  // fig 2 a
  vector[W] gini_coef;
  vector[W] t2080;
  vector[W] mean2080;
  vector[W] t8020;
  matrix[y_max_pad+1,W] bnb_wccdfe_trunc_500; //80/20rule
  matrix[y_max_pad+1,W] bnb_wfrac_trunc_500; //80/20rule
  matrix[y_max_pad+1,W] bnb_wmean_trunc_500; //80/20rule
  {
    array[W] matrix[y_max_pad+1,G*A] bnb_pmf;
    for (w in 1:W) {
      for (ga in 1:G*A) {
        int a = ((ga-1) % 86) + 1;
        int g = ga <= 86 ? 2 : 1; //weight M1 to F85. gender index {'Female':0, 'Male':1}
        bnb_pmf[w,:,ga] = bnb_3_pmf_vec_padding(bnb_mu[g,a,w], bnb_sigma[g,a,w], bnb_gamma[g,a,w], y_max_vec_pad[w], y_max_pad);
      }
    }
    
    for (w in 1:W) {
      vector[y_max_pad+1] tmp_bnb_wpmf_trunc = normalize_by_col(bnb_pmf[w]) * weight;
      bnb_wccdfe_trunc_500[:,w] = reverse(cumulative_sum(reverse(tmp_bnb_wpmf_trunc)));
      vector[y_max_pad+1] seq = linspaced_vector(y_max_pad+1, 0, y_max_pad);
      real mu_t = dot_product(seq, tmp_bnb_wpmf_trunc);
      bnb_wfrac_trunc_500[:,w] = reverse(cumulative_sum(reverse( seq .* tmp_bnb_wpmf_trunc ))) / mu_t;
      bnb_wmean_trunc_500[:,w] = reverse(cumulative_sum(reverse( seq .* tmp_bnb_wpmf_trunc )));

      // trapezoids approx of gini coefficient. need increasing order
      vector[y_max_pad+1] x_vec = reverse(bnb_wccdfe_trunc_500[:,w]);
      vector[y_max_pad+1] y_vec = reverse(bnb_wfrac_trunc_500[:,w]);
      int n = y_max_pad + 1;
      gini_coef[w] = dot_product(x_vec[2:n] - x_vec[1:(n-1)], y_vec[1:(n-1)] + y_vec[2:n]) - 1;

      // 80/20 linear interpolation
      for (i in 1:(y_max_pad+1)) {
        if (bnb_wccdfe_trunc_500[i,w] > 0.2 && bnb_wccdfe_trunc_500[i+1,w] < 0.2) {
          t2080[w] = linear_interpolation(0.2, bnb_wccdfe_trunc_500[i+1,w], bnb_wccdfe_trunc_500[i,w], bnb_wfrac_trunc_500[i+1,w], bnb_wfrac_trunc_500[i,w]);
          mean2080[w] = linear_interpolation(0.2, bnb_wccdfe_trunc_500[i+1,w], bnb_wccdfe_trunc_500[i,w], bnb_wmean_trunc_500[i+1,w], bnb_wmean_trunc_500[i,w]);
          break;
        }
      }
      for (i in 1:(y_max_pad+1)) {
        if (bnb_wfrac_trunc_500[i,w] > 0.8 && bnb_wfrac_trunc_500[i+1,w] < 0.8) {
          t8020[w] = linear_interpolation(0.8, bnb_wfrac_trunc_500[i+1,w], bnb_wfrac_trunc_500[i,w], bnb_wccdfe_trunc_500[i+1,w], bnb_wccdfe_trunc_500[i,w]);
          break;
        }
      }
    }
  }

  // fig 1 c
  matrix[W,1] bnb_trunc_mean;
  {
    array[W] matrix[1,G*A] trunc_mean;
    for (w in 1:W) {
      for (ga in 1:G*A) {
        int a = ((ga-1) % 86) + 1;
        int g = ga <= 86 ? 2 : 1; //weight M1 to F85. gender index {'Female':0, 'Male':1}
        for (i in 1:1) {
          trunc_mean[w,i,ga] = trunc_bnb_3_mean(bnb_mu[g,a,w], bnb_sigma[g,a,w], bnb_gamma[g,a,w], {5000}[i]);
        }
      }
    }
    for (w in 1:W) {
      bnb_trunc_mean[w,:] = to_row_vector(trunc_mean[w] * weight);
    }
  }


  //resample
  matrix[100,W] y_resample;
  {
    int y_max_re = 30000;
    vector[y_max_re+1] bnb_wpmf_trunc_tmp;
    matrix[y_max_re+1, G*A] bnb_pmf_trunc_tmp;
    for (w in 1:W) {
      for (ga in 1:G*A) {
        int a = ((ga-1) % 86) + 1;
        int g = ga <= 86 ? 2 : 1; //weight M1 to F85. gender index {'Female':0, 'Male':1}
        bnb_pmf_trunc_tmp[:,ga] = trunc_bnb_3_pmf_vec(bnb_mu[g,a,w], bnb_sigma[g,a,w], bnb_gamma[g,a,w], y_max_re);
      }
      // normalized weighted pmf
      bnb_wpmf_trunc_tmp = bnb_pmf_trunc_tmp * weight;
      y_resample[:,w] = sample_discrete_rng(linspaced_vector(y_max_re+1, 0, y_max_re), bnb_wpmf_trunc_tmp, 100);
    }
  }



}

