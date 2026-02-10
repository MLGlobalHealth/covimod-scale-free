#ifndef STAN_MATH_PRIM_PROB_CU_BETA_NEG_BINOMIAL_3_LPMF_HPP
#define STAN_MATH_PRIM_PROB_CU_BETA_NEG_BINOMIAL_3_LPMF_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lbeta.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/operands_and_partials.hpp>
#include <cmath>
#include <stan/math.hpp>


extern "C" {
  void calculateLpmf(const int* n_data, const double* mu_data, const double* sigma_data, const double* gamma_data, double* logp, double* p1, double* p2, double* p3, int vec_size);
}


namespace qr_rhs_eng_model_namespace {

/** \ingroup prob_dists
 * Returns the log PMF of the Beta-Negative Binomial distribution with given 
 * number of observations, location parameter, tail parameter and dispersion parameter. 
 * Given containers of matching sizes, returns the log sum of probabilities.
 *
 * @tparam T_n type of number of observations
 * @tparam T_mu type of location parameter
 * @tparam T_sigma type of tail parameter
 * @tparam T_gamma type of dispersion parameter
 * 
 * @param n number of observations
 * @param mu location parameter
 * @param sigma tail parameter
 * @param gamma dispersion parameter
 * @return log probability or log sum of probabilities
 * @throw std::domain_error if mu, sigma, or gamma fails to be positive
 * @throw std::invalid_argument if container sizes mismatch
 */
template <bool propto, typename T_n, typename T_mu, typename T_sigma,
          typename T_gamma,
          stan::require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_n, T_mu, T_sigma, T_gamma>* = nullptr>
inline stan::return_type_t<T_mu, T_sigma, T_gamma> cu_beta_neg_binomial_3_lpmf(const T_n& n, 
                                                    const T_mu& mu,
                                                    const T_sigma& sigma,
                                                    const T_gamma& gamma,
                                                    std::ostream* pstream__) {

  using stan::partials_return_t;
  using stan::ref_type_t;
  
  using stan::is_constant;
  using stan::is_constant_all;
  using stan::VectorBuilder;
  using stan::scalar_seq_view;
  using stan::math::lgamma;
  using stan::math::lbeta;
  using stan::math::size;
  using stan::math::max_size;
  using namespace stan::math;

  using T_partials_return = partials_return_t<T_n, T_mu, T_sigma, T_gamma>;
  using T_mu_ref = ref_type_t<T_mu>;
  using T_sigma_ref = ref_type_t<T_sigma>;
  using T_gamma_ref = ref_type_t<T_gamma>;
  static const char* function = "cu_beta_neg_binomial_3_lpmf";
  check_consistent_sizes(function, "Number of failures", n,
                         "Location parameter", mu,
                         "Tail parameter", sigma,
                         "Dispersion parameter", gamma);
  if (size_zero(n, mu, sigma, gamma)) {
    return 0.0;
  }

  T_mu_ref mu_ref = mu;
  T_sigma_ref sigma_ref = sigma;
  T_gamma_ref gamma_ref = gamma;
  check_positive_finite(function, "Location parameter", mu_ref);
  check_positive_finite(function, "Tail parameter", sigma_ref);
  check_positive_finite(function, "Dispersion parameter", gamma_ref);

  if (!include_summand<propto, T_mu, T_sigma, T_gamma>::value) {
    return 0.0;
  }

  T_partials_return logp(0.0);
  operands_and_partials<T_mu_ref, T_sigma_ref, T_gamma_ref> ops_partials(mu_ref, sigma_ref, gamma_ref);

  scalar_seq_view<T_n> n_vec(n);
  scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
  scalar_seq_view<T_sigma_ref> sigma_vec(sigma_ref);
  scalar_seq_view<T_gamma_ref> gamma_vec(gamma_ref);
  size_t max_size_seq_view = max_size(n, mu, sigma, gamma);

  // Determine whether the support is valid one by one
  for (size_t i = 0; i < max_size_seq_view; i++) {
    if (n_vec[i] < 0) {
      return ops_partials.build(LOG_ZERO);
    }
  }

  std::vector<int> full_n(max_size_seq_view);
  std::vector<double> full_mu(max_size_seq_view);
  std::vector<double> full_sigma(max_size_seq_view);
  std::vector<double> full_gamma(max_size_seq_view);
  std::vector<double> full_logp(max_size_seq_view);
  std::vector<double> p1(max_size_seq_view);
  std::vector<double> p2(max_size_seq_view);
  std::vector<double> p3(max_size_seq_view);


  for (size_t i = 0; i < max_size_seq_view; i++) {
    full_n[i] = value_of(n_vec[i]);
    full_mu[i] = value_of(mu_vec[i]);
    full_sigma[i] = value_of(sigma_vec[i]);
    full_gamma[i] = value_of(gamma_vec[i]);
  }

  calculateLpmf(full_n.data(), full_mu.data(), full_sigma.data(), full_gamma.data(), full_logp.data(), p1.data(), p2.data(), p3.data(), max_size_seq_view);

  for (size_t i = 0; i < max_size_seq_view; i++) {
    logp += full_logp[i];

    if (!is_constant_all<T_mu>::value) {
      ops_partials.edge1_.partials_[i] += p1[i];
    }
    if (!is_constant_all<T_sigma>::value) {
      ops_partials.edge2_.partials_[i] += p2[i];
    }
    if (!is_constant_all<T_gamma>::value) {
      ops_partials.edge3_.partials_[i] += p3[i];
    }
  }
  return ops_partials.build(logp);
}

template <typename T_n, typename T_mu, typename T_sigma, typename T_gamma>
inline stan::return_type_t<T_mu, T_sigma, T_gamma> cu_beta_neg_binomial_3_lpmf(const T_n& n, 
                                                   const T_mu& mu,
                                                   const T_sigma& sigma,
                                                   const T_gamma& gamma,
                                                   std::ostream* pstream__) {
  return cu_beta_neg_binomial_3_lpmf<false>(n, mu, sigma, gamma);
}







}
#endif
