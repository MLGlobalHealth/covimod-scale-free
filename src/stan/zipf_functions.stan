
real H(real a, int y_max) {
  vector[y_max] seq = linspaced_vector(y_max, 1, y_max);
  seq = pow(seq, -a);
  return sum(seq);
}


int discrete_rng(vector probs) {
  int y = 1;
  real u = uniform_rng(0, 1);
  while (u > 0) {
    u = u - probs[y];
    y = y + 1;
  }
  return y - 1;
}

int zipf_rng(real a, int y_max) {
  real Z = H(a, y_max);
  vector[y_max] lprobs = -a * log(linspaced_vector(y_max, 1, y_max)) - log(Z);
  vector[y_max] probs = exp(lprobs);
  return discrete_rng(probs);
}



// zipf distribution
real zipf_lpmf(int y, real a, int y_max) {
  if (y < 1 || y > y_max) {
    reject("y must be between 1 and y_max");
  }
  real lprobs = -a * log(y) - log(H(a, y_max));
  return lprobs;
}

real zipf_lpmf(array[] int y, vector a, int y_max) {
  for (i in 1:size(y)) {
    if (y[i] < 1 || y[i] > y_max) {
      reject("y must be between 1 and y_max");
    }
  }
  int N = size(y);
  vector[N] lprobs;
  for (i in 1:N) {
    lprobs[i] = -a[i] * log(y[i]) - log(H(a[i], y_max));
  }
  return sum(lprobs);
}


real zipf_mean(real a, int y_max) {
  return H(a-1, y_max) / H(a, y_max);
}





