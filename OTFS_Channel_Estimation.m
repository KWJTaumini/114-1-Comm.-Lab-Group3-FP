%% OTFS SISO Channel Estimation (Delay & Doppler) - Paper-based (Alg.1)
% Based on: "A Time Domain-Based Channel Estimator and Data Detector for OTFS Systems"
% Key equations used:
%   Pilot pattern in delay-time grid: (19)
%   Channel model (integer delay): (13), received signal: (14)
%   Estimation: nu_hat (20), Doppler candidates (21), kappa_hat (22), Algorithm 1

clear; clc; 

%% Parameters 
M  = 128;          % number of subcarriers (delay bins)  (Table I)
N  = 16;           % number of time slots               (Table I)
NM = M*N;

DeltaF = 15e3;     % subcarrier spacing (Table I)
T = 1/DeltaF;      % (common OFDM choice) symbol duration (no CP assumed)
% Physical mapping (Eq.(7)): tau = l/(M*DeltaF), nu = kappa/(N*T)

L = 8;             % pilot spacing AND assumed max delay spread length
P = 5;             % number of channel taps/paths (Table I says 5-tap)

SNRdB = 25;        % you can change this

%% 1) Generate random sparse channel (integer delay & integer Doppler indices)
% delay index lp and Doppler index kappap are integers (Eq.(7))
delays = sort(randperm(L, P) - 1).';    % distinct delays in {0,...,L-1}
kappaMax = min(4, floor(N/2)-1);
kappas = randi([-kappaMax, kappaMax], P, 1);   % integer Doppler indices

hp = (randn(P,1) + 1j*randn(P,1)) / sqrt(2*P); % complex path gains

% For reference: physical delay/Doppler
tau_true = delays/(M*DeltaF);           % seconds
nu_trueHz = kappas/(N*T);              % Hz

%% 2) Build delay-time grid with pilots in 0th time slot (Eq.(19))
xp = 1 + 1j;                % pilot symbol (non-zero)
X = zeros(M, N);

pilot_pos = 0:L:(M-1);       % m = 0, L, 2L, ..., M-1
X(pilot_pos+1, 1) = xp;      % n = 0 (MATLAB column 1)

x = X(:);                    % vec(X) (Eq.(3))

%% 3) Pass through time-varying channel in delay-time form (Eq.(13) & Eq.(14))

% Using single Doppler per (active) delay tap for clarity.
% 進通道
r = zeros(NM, 1);
for q = 0:NM-1
    acc = 0;
    for p = 1:P
        l = delays(p);
        if (q - l) >= 0
            acc = acc + hp(p) * exp(1j*2*pi*kappas(p)*(q - l)/NM) * x(q - l + 1);
        end
    end
    r(q+1) = acc;
end

% Add AWGN
sigPow = mean(abs(r).^2);
noisePow = sigPow / 10^(SNRdB/10);
w = sqrt(noisePow/2) * (randn(NM,1) + 1j*randn(NM,1));
r = r + w;

%% 4) Paper-based SISO channel estimation (Algorithm 1, Eq.(20)-(22))
r0 = r(1:M);      % received samples in 0th time slot (r(0:M-1))
x0 = x(1:M);      % transmitted samples in 0th time slot

nu_hat = zeros(L,1);
kappa_hat = zeros(L,1);

mMax = length(pilot_pos) - 1;  % number of "remaining pilots" after q=0

for l = 0:L-1
    % (20): nu_hat = r(l)/x(0)  (note MATLAB index +1)
    nu_hat(l+1) = r0(l+1) / x0(1);

    % (21): Doppler candidates from remaining pilots
    h_list = zeros(mMax, 1);
    for m = 1:mMax
        qp = m*L;       % pilot at q = mL
        qr = l + qp;    % received index for delay tap l
        ratio = r0(qr+1) / (x0(qp+1) * nu_hat(l+1) + eps);
        h_list(m) = imag(log(ratio)) * NM / (2*pi*m*L);  % Eq.(21)
    end

    % (22): kappa_hat = mode(round(|h|)*sign(h))  (h is real here)
    kappa_hat(l+1) = mode(round(abs(h_list).*sign(h_list)));
end

%% 5) Detect P active delays + estimate 5 complex path gains h_hat
% Since you know there are P paths in simulation, pick the P strongest |nu_hat(l)|.
[~, idx] = sort(abs(nu_hat), 'descend');
delay_hat = sort(idx(1:P) - 1);     % estimated active delays (size P)

% 這邊看nu哪裡的值比較大所以抓他們的，決定其delay


% LS estimate of complex gain h for each detected delay using all pilots in n=0 slot
% Model (for a detected delay l, single Doppler k):
%   r(l+mL) ≈ h * exp(j2π k (mL)/NM) * x(mL) + noise
h_hat = zeros(P,1);

for i = 1:P
    l = delay_hat(i);
    k = kappa_hat(l+1);


    m_list = (0:mMax).';                 % <-- 變成 column (K×1)
    q_list = l + m_list*L;               % (K×1)
    
    y = r0(q_list + 1);                  % (K×1)
    a = x0(m_list*L + 1) .* exp(1j*2*pi*k*(m_list*L)/NM);   % (K×1)
    
    h_hat(i) = (a' * y) / (a' * a + eps); % scalar

    % h_hat = argmin SIGMA(y - a * h)^2 = (a' * y) / (a' * a)
end

%% 6) Compare estimated vs true (delay & Doppler)
fprintf('\n=== TRUE paths (delayIndex, kappaIndex]) ===\n');
disp([delays, kappas]);

fprintf('\n=== Estimated paths (delay_hat, kappa_hat, h_hat) ===\n');
for i = 1:P
    l = delay_hat(i);
    fprintf('path#%d: delay_hat=%2d, kappa_hat=%3d\n', ...
        i, l, kappa_hat(l+1));
end

fprintf('\n=== Estimated channel (h_hat, real_h) ===\n');
for i = 1:P
    fprintf('path#%d: h_hat=% .4f%+.4fj, real_h=% .4f%+.4fj,  |h_err|=%.4e\n', ...
        i, real(h_hat(i)), imag(h_hat(i)), real(hp(i)), imag(hp(i)), abs(h_hat(i) - hp(i)));
end



