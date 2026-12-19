export function Landscape() {
  return (
    <svg aria-hidden="true" viewBox="0 0 480 156" className="land">
      <defs>
        <linearGradient id="sun" x2="0" y2="1">
          <stop stopColor="#f48753" />
          <stop offset="1" stopColor="#ffd795" />
        </linearGradient>
        <linearGradient id="fade">
          <stop stopColor="white" stopOpacity="0" />
          <stop offset=".19" stopColor="white" />
          <stop offset=".81" stopColor="white" />
          <stop offset="1" stopColor="white" stopOpacity="0" />
        </linearGradient>
        <mask id="edges">
          <rect width="480" height="156" fill="url(#fade)" />
        </mask>
        <path
          id="pine"
          d="M0 0l-4 12 2-1-5 10 3-1-6 10 4-1-7 12 11-2v6h4v-6l11 2-7-12 4 1-6-10 3 1-5-10 2 1z"
        />
      </defs>
      <g mask="url(#edges)">
        <circle cx="237" cy="68" r="56" fill="url(#sun)" />
        <path
          d="M60 53h86q13-15 29-4 20-4 25 4h16M272 38h31q10-11 24-3l37 3"
          fill="#fce2bd"
        />
        <path
          fill="#efb688"
          d="M0 89l85-24 40 9 48-16 57 33 40-18 29-15 49 25 77-15 55 24v24H0"
        />
        <path
          fill="#d48260"
          d="M0 83l65-8 45 14 38-10 73 25 51-13 47-26 23 11 52-13 86 19v35H0"
        />
        <path
          fill="#955452"
          d="M0 86q68-23 155 8l73 20 62-12 56-20 80 1 54 15v20H0"
        />
        <path fill="#ffd2a1" d="M0 111h480v42H0z" />
        <path
          d="M210 114h60l-38 4 38 3-44 4 28 5-42 5 19-7-34-3 46-5z"
          fill="#fff1c8"
        />
        {[0, 1].map((side) => (
          <g key={side} transform={side ? "translate(480 4) scale(-1 1)" : ""}>
            <path d="M0 97Q104 95 186 116L0 124" fill="#7c4541" />
            {Array.from({ length: 47 }, (_, i) => (
              <use
                key={i}
                href="#pine"
                fill="#7c4541"
                transform={
                  "translate(" +
                  i * 4 +
                  " " +
                  (98 + i * 0.4) +
                  ") scale(" +
                  (0.14 + Math.sin(i * 13 + side) ** 2 * 0.33) +
                  ") translate(0 -42)"
                }
              />
            ))}
            <path fill="#432f36" d="M0 99Q110 101 167 127l40 5-105 7L0 146" />
            {Array.from({ length: 17 }, (_, i) => (
              <use
                key={i}
                href="#pine"
                fill="#432f36"
                transform={
                  "translate(" +
                  (10 + 9 * i) +
                  " " +
                  (109 + i * 0.98) +
                  ") scale(" +
                  (1.9 - i * 0.085) *
                    (0.51 + 0.56 * Math.sin(i * 8 + side) ** 2) +
                  ") translate(0 -43)"
                }
              />
            ))}
          </g>
        ))}
        <g transform="translate(307 105)">
          <path fill="#633c34" d="M0 0h32v15H0z" />
          <path fill="#372b35" d="M-4 1l11-12h18l11 12H13L6-7 0 1Z" />
          <path stroke="#432f36" strokeWidth="4" d="M21-8v-8" />
          <path fill="#ffcc81" d="M3 4h5v7H3zm12 0h4v5h-4zm9 0h4v5h-4z" />
        </g>
        <path
          stroke="#633d35"
          strokeWidth="1.7"
          fill="none"
          d="M142 27q6 0 9 5 3-6 10-7m1-8q4 0 6 4 2-5 7-5m-5 18q4 0 6 4 2-4 6-5"
        />
        <path d="M0 153q137-25 244-9 115-11 236 7v9H0" fill="var(--bg)" />
      </g>
    </svg>
  );
}
