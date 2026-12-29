import React from "react";

export default function PaperPlane() {
  return (
    <div className="flight" aria-hidden="true">
      <svg viewBox="0 0 400 130" fill="none">
        <path
          d="M0 84C93 164 255 79 197 44C144 12 131 142 288 80Q320 68 351 38"
          stroke="currentColor"
          strokeWidth="1.5"
          strokeDasharray="6 7"
          strokeLinecap="round"
        />
      </svg>
      <div className="plane">
        <i />
        <i />
        <i />
        <i />
      </div>
    </div>
  );
}
