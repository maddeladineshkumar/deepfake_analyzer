import React from "react";

export default function WhatsAppBubble({
  previewUrl,
  mediaMeta,
  caption,
  isForwarded,
  verdictCategory,
}) {
  const kind = mediaMeta?.kind || "none";
  const hasMedia = Boolean(previewUrl || mediaMeta?.name);

  return (
    <div className="wa-phone-frame">
      <div className="wa-phone-header">
        <div className="wa-avatar" aria-hidden="true">FG</div>
        <div className="wa-contact-info">
          <div className="wa-contact-name">Family Group (Preview)</div>
          <div className="wa-contact-meta">WhatsApp forward simulation</div>
        </div>
        {verdictCategory && (
          <span className={`wa-mini-badge wa-mini-${verdictCategory.toLowerCase()}`}>
            Checked
          </span>
        )}
      </div>

      <div className="wa-chat-wallpaper">
        <div className="wa-bubble">
          {isForwarded && (
            <div className="wa-forwarded-tag">
              <span aria-hidden="true">&#8618;&#8618;</span> Forwarded many times
            </div>
          )}

          {hasMedia ? (
            <div className="wa-media-slot">
              {kind === "image" && previewUrl && (
                <img
                  src={previewUrl}
                  alt={mediaMeta?.name || "Uploaded image preview"}
                  className="wa-media-image"
                />
              )}
              {kind === "video" && previewUrl && (
                <video
                  src={previewUrl}
                  controls
                  preload="metadata"
                  className="wa-media-video"
                />
              )}
              {kind === "audio" && previewUrl && (
                <div className="wa-audio-box">
                  <div className="wa-audio-label">
                    Voice Note &middot; {mediaMeta?.name}
                  </div>
                  <audio src={previewUrl} controls className="wa-media-audio" />
                </div>
              )}
              {!previewUrl && mediaMeta?.name && (
                <div className="wa-demo-media-placeholder">
                  <div className="wa-demo-icon" aria-hidden="true">
                    {kind === "audio" ? "🎙️" : kind === "video" ? "🎬" : "🖼️"}
                  </div>
                  <div className="wa-demo-filename">{mediaMeta.name}</div>
                  <div className="wa-demo-sub">
                    Demo metadata preview (no raw local file attached)
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="wa-empty-media">
              Drop an image, audio note, or video to preview it inside a WhatsApp bubble.
            </div>
          )}

          {caption && caption.trim() && (
            <p className="wa-caption regional-text">{caption}</p>
          )}

          <div className="wa-meta-row">
            <span>{mediaMeta?.name ? mediaMeta.name.slice(0, 22) : "Ready"}</span>
            <span>Just now ✓✓</span>
          </div>
        </div>
      </div>
    </div>
  );
}
