function s = kmx_tone_burst(dt, f0, n_cycles)
% KMX_TONE_BURST Sine burst of n_cycles at f0 with a Tukey window (ratio 0.2), sampled at dt.
nb = round(n_cycles / f0 / dt);
x = (0:nb - 1) / (nb - 1); a = 0.2;
w = ones(1, nb);
w(x < a/2) = 0.5 * (1 + cos(2*pi/a * (x(x < a/2) - a/2)));
w(x > 1 - a/2) = 0.5 * (1 + cos(2*pi/a * (x(x > 1 - a/2) - 1 + a/2)));
s = sin(2*pi*f0*(0:nb - 1)*dt) .* w;
end
