if (!nzchar(Sys.getenv("RETICULATE_PYTHON"))) {
  python <- if (nzchar(Sys.which("poetry"))) {
    system2("poetry", c("env", "info", "--executable"), stdout = TRUE)
  } else Sys.which("python")
  Sys.setenv(RETICULATE_PYTHON = python)
}
default_rng <- reticulate::import("numpy.random")$default_rng
uniform <- function(seed, size) {
  default_rng(as.integer(seed))$random(as.integer(size))
}

simulations <- function(reps, workers, fun) {
  j <- seq_len(reps) - 1L
  parallel::mclapply(j, fun, mc.cores = workers, mc.set.seed = FALSE)
}

target <- function(eta, h, w, y) {
  total <- sum(w * y)
  score <- function(t) total - sum(w * plogis(eta + t * h))
  uniroot(score, c(-40, 40), tol = 1e-12)$root
}

# Tables 1 and S.1. Columns alternate treatment and control in the eight strata.
binary_tables <- function(reps) {
  rng <- default_rng(42L)
  x <- as.matrix(expand.grid(0:1, 0:1, 0:1))[, 3:1]
  paired <- function(r) as.vector(rbind(c(r), c(1 - r)))
  p <- paired(plogis(x %*% c(1.5, 4.5, -3)))
  gammas <- c(-2, 2)
  risks <- sapply(gammas, function(gamma) paired(plogis((x - 0.5) %*% c(1, 1.5, gamma))))
  low <- pmin(risks[, 1], risks[, 2])
  high <- pmax(risks[, 1], risks[, 2])
  counts <- rng$multinomial(5000L, p / 8, size = as.integer(2 * reps))
  storage.mode(counts) <- "integer"
  draws <- rng$multinomial(counts, cbind(low, high - low, 1 - high))
  treated <- seq(1, 16, by = 2)
  design <- cbind(1, x)
  fit <- function(row) {
    events <- row[treated]
    n <- events + row[treated + 1]
    beta <- numeric(4)
    for (i in 1:40) {
      g <- c(plogis(design %*% beta))
      score <- crossprod(design, events - n * g) - 0.01 * beta
      if (max(abs(score)) < 1e-8) break
      info <- crossprod(design, (n * g * (1 - g)) * design)
      beta <- beta + solve(info + diag(0.01, 4), score)
    }
    paired(g)
  }
  # Exchange the two folds before fitting the evaluation-fold updates.
  other <- c(seq_len(reps) + reps, seq_len(reps))
  fitted <- t(apply(counts, 1, fit))[other, ]
  estimates <- function(n, y, q, inv) {
    nx <- n[, treated, drop = FALSE] + n[, treated + 1, drop = FALSE]
    size <- rowSums(nx)
    nx <- nx[, rep(1:8, each = 2), drop = FALSE]
    base <- rowSums(nx * q + inv * (y - n * q))
    eta <- qlogis(q)
    weights <- n * inv
    total <- rowSums(y * inv)
    update <- function(h) {
      t <- numeric(nrow(n))
      for (i in 1:40) {
        f <- plogis(eta + t * h)
        score <- total - rowSums(weights * f)
        if (max(abs(score) / size) < 1e-12) break
        t <- t + score / rowSums(weights * h * f * (1 - f))
      }
      rowSums(nx * f)
    }
    cbind(base, update(1), update(inv)) / size - 1
  }

  main <- population <- NULL
  for (upper in c(1, 0.95)) {
    inv <- 1 / pmin(pmax(fitted, 0.05), upper)
    pop_inv <- 1 / pmin(pmax(p, 0.05), upper)
    columns <- NULL
    for (k in 1:2) {
      q <- risks[, k]
      events <- draws[, , 1] + sweep(draws[, , 2], 2, q > low, "*")
      init <- sapply(list(treated, treated + 1), function(d) {
        (rowSums(events[, d]) + 0.5) / (rowSums(counts[, d]) + 1)
      })
      est <- estimates(counts, events, init[other, rep(1:2, 8)], inv)
      paired_est <- (est[seq_len(reps), ] + est[seq_len(reps) + reps, ]) / 2
      columns <- cbind(columns, colMeans(paired_est), sqrt(colMeans(paired_est^2)))

      intercept <- rep(rowSums(matrix(p * q, 2)) / rowSums(matrix(p, 2)), 8)
      limits <- estimates(t(p), t(p * q), t(intercept), t(pop_inv))
      score <- sum(p * pop_inv * (intercept - q)) / 8
      stats <- c(limits[1], score, limits[2:3] - limits[1])
      population <- rbind(population, c(gammas[k], 100 * stats))
    }
    main <- rbind(main, 100 * columns)
  }
  list(table1 = main, tableS1 = population)
}

# Tables 2 and S.2. The control arm uses 1 - Y.
logistic_sample <- function(n, gamma, j) {
  u <- matrix(uniform(c(42, n, gamma, j), 4 * n), n)
  x1 <- 2 * u[, 1] - 1
  x2 <- 2 * u[, 2] - 1
  x <- cbind(1, x1, x2)
  a <- u[, 3] < plogis(gamma * x1 + x2)
  y <- (u[, 4] < plogis(ifelse(a, 0.5 + x1 + x2, -0.5 + x1 - 0.5 * x2))) == a
  arm <- cbind(a, !a)
  obs <- cbind(seq_len(n), 1L + !a)
  first <- seq_len(n / 2)
  second <- first + n / 2
  family <- binomial()
  fit <- function(train, test) {
    predict_logit <- function(i, response) {
      model <- glm.fit(x[i, ], response[i], family = family, control = list(epsilon = 1e-12))
      x[test, ] %*% model$coefficients
    }
    cbind(predict_logit(train, a), predict_logit(train[a[train]], y),
          predict_logit(train[!a[train]], y))
  }

  analyse <- function(pred, full = FALSE) {
    p <- pmin(0.95, pmax(0.05, plogis(pred[, 1])))
    inv <- 1 / cbind(p, 1 - p)
    w <- inv[obs]
    eta <- pred[, 2:3]
    q <- plogis(eta)
    v <- q * (1 - q)
    mu <- q[, 1] + q[, 2] - 1
    residual <- w * (y - q[obs])

    # Pool derivatives across both folds, including for fold-specific targeting.
    adj <- matrix(0, n, 2)
    for (d in 1:2) {
      vi <- v[, d] * arm[, d]
      info <- crossprod(x, vi * x)
      deriv <- crossprod(x, cbind(v[, d], vi * inv[, d]))
      adj <- adj + arm[, d] * (y - q[, d]) * (x %*% solve(info, deriv))
    }
    se <- function(z) sd(z) * sqrt(n - 1) / n
    corrected <- function(k) se(mu + adj[, 1] + k * (residual - adj[, 2]))
    observed_eta <- eta[obs]
    update <- function(h, fold = FALSE) {
      observed_h <- h[obs]
      solve_t <- function(i) target(observed_eta[i], observed_h[i], w[i], y[i])
      t <- if (fold) {
        rep(c(solve_t(first), solve_t(second)), each = n / 2)
      } else {
        solve_t(seq_len(n))
      }
      f <- plogis(eta + t * h)
      updated <- f[, 1] + f[, 2] - 1
      k <- sum(h * v) / sum(h * v * arm * inv)
      c(mean(updated), se(updated + w * (y - f[obs])), corrected(k))
    }
    if (full) return(rbind(full = update(inv)))
    rows <- rbind(pooled = update(inv))
    if (n == 4000) {
      z <- mu + residual
      rows <- rbind(aug = c(mean(z), se(z), corrected(1)), weighted = update(matrix(1, n, 2)), rows)
    }
    if (gamma == 5) rows <- rbind(rows, fold = update(inv, TRUE))
    rows
  }
  cross <- rbind(fit(second, first), fit(first, second))
  rbind(analyse(cross), if (gamma == 5) analyse(fit(seq_len(n), seq_len(n)), TRUE))
}

logistic_tables <- function(reps, workers) {
  # Average the logistic risks over X1 analytically, then integrate over X2.
  risk <- function(z) (log1p(exp(z + 1)) - log1p(exp(z - 1))) / 2
  truth <- integrate(function(x) risk(0.5 + x) + risk(0.5 + 0.5 * x) - 1, -1, 1)$value / 2
  run <- function(n, gamma) {
    samples <- simulations(reps, workers, function(j) logistic_sample(n, gamma, j))
    draws <- simplify2array(samples)
    t(apply(draws, 1, function(z) {
      se <- t(z[2:3, ])
      coverage <- abs(z[1, ] - truth) <= qnorm(0.975) * se
      100 * c(sd(z[1, ]), colMeans(se), colMeans(coverage))
    }))
  }
  main <- c("aug", "weighted", "pooled")
  fits <- c("full", "fold", "pooled")
  shared <- run(4000, 5)
  list(
    table2 = rbind(cbind(3, run(4000, 3)[main, ]), cbind(5, shared[main, ])),
    tableS2 = rbind(cbind(1000, run(1000, 5)[fits, ]), cbind(4000, shared[fits, ]))
  )
}

# Table S.3. Nadaraya-Watson regression on the treated observations.
# Prefix counts on x1 blocks and x2 ranks. Treat each observation as a unit
# plus (n + 1) per success, so one prefix sum records both counts exactly.
box <- function(x, y, test, h, block = 16L) {
  n <- nrow(x)
  m <- nrow(test)
  if (!n) return(rep(0.5, m))
  ix <- order(x[, 1], method = "radix")
  iy <- order(x[, 2], method = "radix")
  rank <- order(iy, method = "radix")[ix]
  value <- 1 + (n + 1) * y[ix]
  counts <- matrix(0, n + 1, ceiling(n / block) + 1)
  counts[cbind(rank + 1, (seq_len(n) - 1L) %/% block + 2L)] <- value
  counts <- matrixStats::rowCumsums(matrixStats::colCumsums(counts))
  bottom <- findInterval(test[, 2] - h, x[iy, 2], left.open = TRUE)
  top <- findInterval(test[, 2] + h, x[iy, 2])
  strip <- function(end) {
    col <- end %/% block + 1L
    total <- counts[cbind(top + 1L, col)] - counts[cbind(bottom + 1L, col)]
    # Evaluate the remaining partial block directly.
    size <- end %% block
    obs <- rep.int(seq_len(m), size)
    j <- sequence(size, from = end - size + 1L)
    rest <- value[j] * (rank[j] > bottom[obs] & rank[j] <= top[obs])
    total + diff(c(0, cumsum(rest))[c(1L, 1L + cumsum(size))])
  }
  result <- strip(findInterval(test[, 1] + h, x[ix, 1])) -
    strip(findInterval(test[, 1] - h, x[ix, 1], left.open = TRUE))
  sizes <- result %% (n + 1)
  ifelse(sizes == 0, 0.5, (result %/% (n + 1)) / sizes)
}

smooth <- function(x) {
  z <- pmin(pmax(x, 0), 1)
  z * z * (3 - 2 * z)
}

kernel_sample <- function(n, j) {
  u <- matrix(uniform(c(42, 3, n, j), 4 * n), n)
  x <- matrix(u[, 1:2], n, 2, byrow = TRUE)
  rise <- smooth(10 * (x[, 1] - 0.6))
  g <- sqrt(x[, 1]) * (0.1 + 0.8 * rise)
  q1 <- 0.24 + 0.70 * rise + 0.02 * rowSums(smooth(x))
  a <- u[, 3] < g
  y <- u[, 4] < ifelse(a, q1, 0.3)
  m <- n / 2
  bins <- ceiling(m^0.4)
  group <- floor(x[, 1] * bins) + 1
  thresholds <- c(0.065 * (16000 / n)^0.1, 5 / (sqrt(n) * log(n)))

  fold <- function(train, test) {
    treated <- train[a[train]]
    controls <- train[!a[train]]
    risk <- box(x[treated, , drop = FALSE], y[treated], x[test, ], m^(-1 / 6))
    q0 <- if (length(controls)) mean(y[controls]) else 0.5
    bound <- 1 / (m + 2)
    q <- pmin(pmax(cbind(risk, q0), bound), 1 - bound)
    sizes <- tabulate(group[train], bins)
    hist <- tabulate(group[treated], bins) / sizes
    hist[sizes == 0] <- 0.5

    eta <- qlogis(q)
    obs <- cbind(seq_len(m), 1L + !a[test])
    observed <- eta[obs]
    response <- y[test]
    probabilities <- lapply(list(g[test], hist[group[test]]), function(p) cbind(p, 1 - p))
    rows <- NULL
    for (tau in thresholds) {
      for (prop in probabilities) {
        inv <- 1 / pmax(prop, tau)
        w <- inv[obs]
        weighted <- target(observed, 1, w, response)
        clever <- target(observed, w, w, response)
        for (f in list(q, plogis(eta + weighted), plogis(eta + clever * inv))) {
          z <- f[, 1] + f[, 2] - 1 + w * (response - f[obs])
          rows <- rbind(rows, c(mean(z), mean(z^2), max(abs(f - q))))
        }
      }
    }
    rows
  }
  first <- seq_len(m)
  second <- first + m
  left <- fold(first, second)
  right <- fold(second, first)
  result <- (left + right) / 2
  result[, 3] <- pmax(left[, 3], right[, 3])
  result
}

kernel_tables <- function(reps, workers) {
  run <- function(n) {
    samples <- simulations(reps, workers, function(j) kernel_sample(n, j))
    draws <- simplify2array(samples)
    rows <- t(apply(draws, 1, function(z) {
      error <- z[1, ] + 0.195
      se <- sqrt((z[2, ] - z[1, ]^2) / n)
      coverage <- abs(error) <= qnorm(0.975) * se
      stats <- c(mean(error), sd(error), mean(se), sqrt(mean(error^2)), mean(coverage))
      c(n, 100 * stats, mean(z[3, ]))
    }))
    rows[seq(1, 12, by = 3), 7] <- NA
    rows
  }
  # Group the three sample sizes within each threshold and propensity model.
  rows <- do.call(rbind, lapply(c(1000, 4000, 16000), run))
  list(tableS3 = rows[order(rep(1:4, each = 3, times = 3)), ])
}

write_tables <- function(directory, tables) {
  dir.create(directory, recursive = TRUE, showWarnings = FALSE)
  for (name in sort(names(tables))) {
    values <- tables[[name]]
    fields <- matrix(sprintf("%.2f", values), nrow(values))
    if (name != "table1") fields[, 1] <- as.character(values[, 1])
    if (name == "tableS3") {
      fields[, 7] <- ifelse(is.na(values[, 7]), "", sprintf("%.3f", values[, 7]))
    }
    lines <- apply(fields, 1, paste, collapse = ",")
    writeLines(lines, file.path(directory, paste0(name, ".csv")))
    writeLines(c(lines, ""))
  }
}

main <- function(args) {
  option <- function(key, default) {
    if (key %in% args) args[match(key, args) + 1] else default
  }
  study <- match.arg(option("--study", "all"), c("all", "binary", "logistic", "kernel"))
  workers <- as.integer(option("--workers", if (.Platform$OS.type == "windows") 1 else 4))
  out <- option("--out", "results_r")
  tables <- list()
  if (study %in% c("all", "binary")) tables <- binary_tables(5000L)
  if (study %in% c("all", "logistic")) {
    tables <- c(tables, logistic_tables(2500L, workers))
  }
  if (study %in% c("all", "kernel")) {
    tables <- c(tables, kernel_tables(2000L, workers))
  }
  write_tables(out, tables)
}

if (sys.nframe() == 0L) main(commandArgs(trailingOnly = TRUE))
