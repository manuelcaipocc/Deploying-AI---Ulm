clear; clc; close all;

%% ============================================================
% Exercise 4: Gaussian distributions, ROC, DP, EOp, EOd, PPV, ACC
% Assumption:
% y_hat = 1 if x >= tau
%
% q0: positive density for A = 0
% p0: negative density for A = 0
% q1: positive density for A = 1
% p1: negative density for A = 1
%
% For PPV, ACC, and DP we need base rates.
% Since the exercise does not explicitly give priors, we assume:
% P(Y=1|A=0) = P(Y=1|A=1) = 0.5
%% ============================================================

%% Parameters

mu_q0 = 6.5; var_q0 = 0.5;
mu_p0 = 4.5; var_p0 = 0.3;

mu_q1 = 6.0; var_q1 = 0.9;
mu_p1 = 4.0; var_p1 = 0.7;

sigma_q0 = sqrt(var_q0);
sigma_p0 = sqrt(var_p0);
sigma_q1 = sqrt(var_q1);
sigma_p1 = sqrt(var_p1);

% Priors
pi0 = 0.5;   % P(Y=1 | A=0)
pi1 = 0.5;   % P(Y=1 | A=1)

% Given threshold for A = 0
tau_x = 5.55;

%% Helper functions

normal_pdf = @(x, mu, sigma) normpdf(x, mu, sigma);

% Since y_hat = 1 if x >= tau:
% TPR = P(x >= tau | Y=1, A=a)
% FPR = P(x >= tau | Y=0, A=a)
survival = @(tau, mu, sigma) 1 - normcdf(tau, mu, sigma);

metrics = @(tau, mu_q, sig_q, mu_p, sig_p, pi) compute_metrics( ...
    tau, mu_q, sig_q, mu_p, sig_p, pi);

%% ============================================================
% 4a - Plot all four densities
%% ============================================================

x = linspace(1, 9, 1000);

q0 = normal_pdf(x, mu_q0, sigma_q0);
p0 = normal_pdf(x, mu_p0, sigma_p0);
q1 = normal_pdf(x, mu_q1, sigma_q1);
p1 = normal_pdf(x, mu_p1, sigma_p1);

figure;
plot(x, q0, 'LineWidth', 2); hold on;
plot(x, p0, 'LineWidth', 2);
plot(x, q1, 'LineWidth', 2);
plot(x, p1, 'LineWidth', 2);
grid on;

xlabel('x');
ylabel('Density');
title('Gaussian probability density functions');
legend('q_0(x): positive, A=0', ...
       'p_0(x): negative, A=0', ...
       'q_1(x): positive, A=1', ...
       'p_1(x): negative, A=1', ...
       'Location', 'best');

%% ============================================================
% 4a - ROC curves
%% ============================================================

tau_grid = linspace(1, 9, 2000);

TPR0 = survival(tau_grid, mu_q0, sigma_q0);
FPR0 = survival(tau_grid, mu_p0, sigma_p0);

TPR1 = survival(tau_grid, mu_q1, sigma_q1);
FPR1 = survival(tau_grid, mu_p1, sigma_p1);

figure;
plot(FPR0, TPR0, 'LineWidth', 2); hold on;
plot(FPR1, TPR1, 'LineWidth', 2);
plot([0 1], [0 1], '--', 'LineWidth', 1.5);
grid on;

xlabel('FPR');
ylabel('TPR');
title('ROC curves');
legend('ROC_{A=0}', 'ROC_{A=1}', 'Random classifier', ...
       'Location', 'southeast');

%% ============================================================
% Metrics for tau_x = 5.55 for A = 0
%% ============================================================

m0_tau_x = metrics(tau_x, mu_q0, sigma_q0, mu_p0, sigma_p0, pi0);

fprintf('\n============================================================\n');
fprintf('Metrics for A = 0 at tau_x = %.4f\n', tau_x);
fprintf('============================================================\n');
print_metrics(m0_tau_x);

%% ============================================================
% Find tau_y for DP
%
% DP means:
% P(y_hat = 1 | A=0) = P(y_hat = 1 | A=1)
%
% With priors:
% PPR_a = pi_a * TPR_a + (1 - pi_a) * FPR_a
%% ============================================================

target_PPR = m0_tau_x.PPR;

dp_objective = @(tau_y) metrics(tau_y, mu_q1, sigma_q1, mu_p1, sigma_p1, pi1).PPR ...
                        - target_PPR;

tau_y_DP = fzero(dp_objective, [1, 9]);

m1_tau_y_DP = metrics(tau_y_DP, mu_q1, sigma_q1, mu_p1, sigma_p1, pi1);

fprintf('\n============================================================\n');
fprintf('DP threshold pair\n');
fprintf('============================================================\n');
fprintf('tau_x = %.6f\n', tau_x);
fprintf('tau_y = %.6f\n', tau_y_DP);
fprintf('\nA = 0 metrics at tau_x:\n');
print_metrics(m0_tau_x);
fprintf('\nA = 1 metrics at tau_y for DP:\n');
print_metrics(m1_tau_y_DP);

fprintf('\nDP check:\n');
fprintf('PPR(A=0) = %.6f\n', m0_tau_x.PPR);
fprintf('PPR(A=1) = %.6f\n', m1_tau_y_DP.PPR);
fprintf('Delta PPR = %.6e\n', m0_tau_x.PPR - m1_tau_y_DP.PPR);

fprintf('\nExercise 4c values for DP:\n');
fprintf('Delta PPV = %.6f\n', m0_tau_x.PPV - m1_tau_y_DP.PPV);
fprintf('Delta ACC = %.6f\n', m0_tau_x.ACC - m1_tau_y_DP.ACC);

%% ============================================================
% Find tau_y for EOp
%
% EOp means:
% TPR(A=0) = TPR(A=1)
%% ============================================================

target_TPR = m0_tau_x.TPR;

eop_objective = @(tau_y) metrics(tau_y, mu_q1, sigma_q1, mu_p1, sigma_p1, pi1).TPR ...
                         - target_TPR;

tau_y_EOp = fzero(eop_objective, [1, 9]);

m1_tau_y_EOp = metrics(tau_y_EOp, mu_q1, sigma_q1, mu_p1, sigma_p1, pi1);

fprintf('\n============================================================\n');
fprintf('EOp threshold pair\n');
fprintf('============================================================\n');
fprintf('tau_x = %.6f\n', tau_x);
fprintf('tau_y = %.6f\n', tau_y_EOp);
fprintf('\nA = 0 metrics at tau_x:\n');
print_metrics(m0_tau_x);
fprintf('\nA = 1 metrics at tau_y for EOp:\n');
print_metrics(m1_tau_y_EOp);

fprintf('\nEOp check:\n');
fprintf('TPR(A=0) = %.6f\n', m0_tau_x.TPR);
fprintf('TPR(A=1) = %.6f\n', m1_tau_y_EOp.TPR);
fprintf('Delta TPR = %.6e\n', m0_tau_x.TPR - m1_tau_y_EOp.TPR);

fprintf('\nExercise 4c values for EOp:\n');
fprintf('Delta PPV = %.6f\n', m0_tau_x.PPV - m1_tau_y_EOp.PPV);
fprintf('Delta ACC = %.6f\n', m0_tau_x.ACC - m1_tau_y_EOp.ACC);

%% ============================================================
% Check whether EOp also includes DP
%% ============================================================

fprintf('\n============================================================\n');
fprintf('Does EOp also include DP?\n');
fprintf('============================================================\n');

fprintf('PPR(A=0) at EOp pair = %.6f\n', m0_tau_x.PPR);
fprintf('PPR(A=1) at EOp pair = %.6f\n', m1_tau_y_EOp.PPR);
fprintf('Delta PPR = %.6f\n', m0_tau_x.PPR - m1_tau_y_EOp.PPR);

if abs(m0_tau_x.PPR - m1_tau_y_EOp.PPR) < 1e-6
    fprintf('Conclusion: Yes, this EOp pair also satisfies DP.\n');
else
    fprintf('Conclusion: No, this EOp pair does NOT satisfy DP.\n');
end

%% ============================================================
% 4b - Justification why EOd cannot be achieved
%
% EOd means both:
% TPR(A=0) = TPR(A=1)
% FPR(A=0) = FPR(A=1)
%
% For fixed tau_x = 5.55:
% tau_y required by TPR equality is different from tau_y required by FPR equality.
%% ============================================================

target_FPR = m0_tau_x.FPR;

fpr_objective = @(tau_y) metrics(tau_y, mu_q1, sigma_q1, mu_p1, sigma_p1, pi1).FPR ...
                         - target_FPR;

tau_y_FPR_equal = fzero(fpr_objective, [1, 9]);

m1_tau_y_FPR_equal = metrics(tau_y_FPR_equal, mu_q1, sigma_q1, mu_p1, sigma_p1, pi1);

fprintf('\n============================================================\n');
fprintf('EOd check\n');
fprintf('============================================================\n');

fprintf('For TPR equality, tau_y = %.6f\n', tau_y_EOp);
fprintf('At this tau_y, FPR(A=0) = %.6f, FPR(A=1) = %.6f\n', ...
    m0_tau_x.FPR, m1_tau_y_EOp.FPR);

fprintf('\nFor FPR equality, tau_y = %.6f\n', tau_y_FPR_equal);
fprintf('At this tau_y, TPR(A=0) = %.6f, TPR(A=1) = %.6f\n', ...
    m0_tau_x.TPR, m1_tau_y_FPR_equal.TPR);

fprintf('\nConclusion: EOd cannot be achieved for tau_x = %.4f because the tau_y\n', tau_x);
fprintf('needed to equalize TPR is different from the tau_y needed to equalize FPR.\n');

%% ============================================================
% 4d - PPV and ACC as functions of threshold tau
%
% Common threshold tau for both groups A=0 and A=1.
% Find:
% tau_PPV where Delta PPV = 0 and 4 < tau_PPV < 6
% tau_ACC where Delta ACC = 0 and 4 < tau_ACC < 6
%% ============================================================

tau_common = linspace(4, 6, 1000);

PPV0 = zeros(size(tau_common));
PPV1 = zeros(size(tau_common));
ACC0 = zeros(size(tau_common));
ACC1 = zeros(size(tau_common));

for i = 1:length(tau_common)
    m0 = metrics(tau_common(i), mu_q0, sigma_q0, mu_p0, sigma_p0, pi0);
    m1 = metrics(tau_common(i), mu_q1, sigma_q1, mu_p1, sigma_p1, pi1);

    PPV0(i) = m0.PPV;
    PPV1(i) = m1.PPV;
    ACC0(i) = m0.ACC;
    ACC1(i) = m1.ACC;
end

figure;
plot(tau_common, PPV0, 'LineWidth', 2); hold on;
plot(tau_common, PPV1, 'LineWidth', 2);
grid on;

xlabel('\tau');
ylabel('PPV');
title('PPV as a function of threshold');
legend('PPV, A=0', 'PPV, A=1', 'Location', 'best');

figure;
plot(tau_common, ACC0, 'LineWidth', 2); hold on;
plot(tau_common, ACC1, 'LineWidth', 2);
grid on;

xlabel('\tau');
ylabel('ACC');
title('ACC as a function of threshold');
legend('ACC, A=0', 'ACC, A=1', 'Location', 'best');

delta_ppv_fun = @(tau) metrics(tau, mu_q0, sigma_q0, mu_p0, sigma_p0, pi0).PPV ...
                       - metrics(tau, mu_q1, sigma_q1, mu_p1, sigma_p1, pi1).PPV;

delta_acc_fun = @(tau) metrics(tau, mu_q0, sigma_q0, mu_p0, sigma_p0, pi0).ACC ...
                       - metrics(tau, mu_q1, sigma_q1, mu_p1, sigma_p1, pi1).ACC;

tau_PPV = fzero(delta_ppv_fun, [4, 6]);
tau_ACC = fzero(delta_acc_fun, [4, 6]);

m0_tau_PPV = metrics(tau_PPV, mu_q0, sigma_q0, mu_p0, sigma_p0, pi0);
m1_tau_PPV = metrics(tau_PPV, mu_q1, sigma_q1, mu_p1, sigma_p1, pi1);

m0_tau_ACC = metrics(tau_ACC, mu_q0, sigma_q0, mu_p0, sigma_p0, pi0);
m1_tau_ACC = metrics(tau_ACC, mu_q1, sigma_q1, mu_p1, sigma_p1, pi1);

fprintf('\n============================================================\n');
fprintf('Exercise 4d\n');
fprintf('============================================================\n');

fprintf('\ntau_PPV where Delta PPV = 0:\n');
fprintf('tau_PPV = %.6f\n', tau_PPV);
fprintf('PPV(A=0) = %.6f\n', m0_tau_PPV.PPV);
fprintf('PPV(A=1) = %.6f\n', m1_tau_PPV.PPV);
fprintf('Delta PPV = %.6e\n', m0_tau_PPV.PPV - m1_tau_PPV.PPV);

fprintf('\ntau_ACC where Delta ACC = 0:\n');
fprintf('tau_ACC = %.6f\n', tau_ACC);
fprintf('ACC(A=0) = %.6f\n', m0_tau_ACC.ACC);
fprintf('ACC(A=1) = %.6f\n', m1_tau_ACC.ACC);
fprintf('Delta ACC = %.6e\n', m0_tau_ACC.ACC - m1_tau_ACC.ACC);

%% ============================================================
% Local functions
%% ============================================================

function m = compute_metrics(tau, mu_q, sig_q, mu_p, sig_p, pi)
    % TPR = P(score >= tau | true positive distribution)
    TPR = 1 - normcdf(tau, mu_q, sig_q);

    % FPR = P(score >= tau | true negative distribution)
    FPR = 1 - normcdf(tau, mu_p, sig_p);

    % Positive prediction rate
    PPR = pi * TPR + (1 - pi) * FPR;

    % Positive predictive value
    if PPR > 0
        PPV = pi * TPR / PPR;
    else
        PPV = NaN;
    end

    % Accuracy
    ACC = pi * TPR + (1 - pi) * (1 - FPR);

    m.TPR = TPR;
    m.FPR = FPR;
    m.PPR = PPR;
    m.PPV = PPV;
    m.ACC = ACC;
end

function print_metrics(m)
    fprintf('TPR = %.6f\n', m.TPR);
    fprintf('FPR = %.6f\n', m.FPR);
    fprintf('PPR = %.6f\n', m.PPR);
    fprintf('PPV = %.6f\n', m.PPV);
    fprintf('ACC = %.6f\n', m.ACC);
end