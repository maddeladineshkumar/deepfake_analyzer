import React, { useRef, useState } from "react";
import { NavLink } from "react-router-dom";
import {
  ScanLine,
  FlaskConical,
  Compass,
  BookOpen,
  Settings2,
  UserRound,
  X,
  RefreshCw,
} from "lucide-react";
import { useAnalysis } from "../App.jsx";

const links = [
  ["/", "Analyzer", ScanLine],
  ["/forensics", "Forensic Lab", FlaskConical],
  ["/explorer", "Explorer", Compass],
  ["/telemetry", "Guide", BookOpen],
];
const storageKey = "panic-shield.profile";
function readProfile() {
  try {
    return JSON.parse(localStorage.getItem(storageKey));
  } catch {
    return null;
  }
}

function Profile({ user, setUser, close }) {
  const [profile, setProfile] = useState(readProfile);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const { targetLanguage, setTargetLanguage } = useAnalysis();
  async function enter(e) {
    e.preventDefault();
    if (user) {
      setUser("");
      setTargetLanguage("auto");
      close();
      return;
    }
    if (!window.PublicKeyCredential) {
      setError("Passkeys require a supported browser on HTTPS or localhost.");
      return;
    }
    setBusy(true);
    setError("");
    try {
      const challenge = crypto.getRandomValues(new Uint8Array(32));
      if (profile) {
        const credential = await navigator.credentials.get({
          publicKey: {
            challenge,
            allowCredentials: [
              { id: new Uint8Array(profile.id), type: "public-key" },
            ],
            userVerification: "required",
          },
        });
        if (credential.id !== profile.credential) throw new Error();
        setTargetLanguage(profile.language);
        setUser(profile.name);
      } else {
        const name = e.currentTarget.elements.nickname.value.trim();
        if (!name) {
          setError("Enter a display name.");
          return;
        }
        const credential = await navigator.credentials.create({
          publicKey: {
            challenge,
            rp: { name: "Panic Shield" },
            user: {
              name,
              displayName: name,
              id: crypto.getRandomValues(new Uint8Array(16)),
            },
            pubKeyCredParams: [
              { alg: -7, type: "public-key" },
              { alg: -257, type: "public-key" },
            ],
            authenticatorSelection: {
              userVerification: "required",
              residentKey: "preferred",
            },
          },
        });
        const data = {
          name,
          credential: credential.id,
          id: Array.from(new Uint8Array(credential.rawId)),
          language: targetLanguage,
        };
        localStorage.setItem(storageKey, JSON.stringify(data));
        setProfile(data);
        setUser(name);
      }
      close();
    } catch {
      setError(
        "Passkey unavailable or cancelled. Try again or continue as a guest.",
      );
    } finally {
      setBusy(false);
    }
  }
  return (
    <form onSubmit={enter}>
      <div className="emblem" aria-hidden="true">
        <div>
          {Array.from({ length: 9 }, (_, i) => (
            <img key={i} style={{ "--layer": i }} src="/shield.svg" alt="" />
          ))}
        </div>
      </div>
      <h2>{user || (profile ? "Welcome back" : "Create a local profile")}</h2>
      <p>
        This browser remembers your name and preferred report language. Use a
        passkey to reopen your profile. Media and reports aren’t saved to it.
      </p>
      {!user && !profile && (
        <input
          name="nickname"
          aria-label="Display name"
          placeholder="Display name"
          required
          maxLength={32}
        />
      )}
      {error && <p role="alert">{error}</p>}
      <button disabled={busy} className="btn-primary">
        {user
          ? "Sign out"
          : busy
            ? "Waiting for passkey…"
            : profile
              ? "Sign in with passkey"
              : "Create passkey"}
      </button>
      {user ? (
        <button
          type="button"
          className="btn-ghost"
          onClick={() => {
            localStorage.setItem(
              storageKey,
              JSON.stringify({ ...profile, language: targetLanguage }),
            );
            close();
          }}
        >
          Save current language
        </button>
      ) : (
        <button type="button" className="btn-ghost" onClick={close}>
          Continue as guest
        </button>
      )}
    </form>
  );
}

export default function Navbar() {
  const { apiBaseUrl, setApiBaseUrl, healthStatus, refreshHealth } =
    useAnalysis();
  const [user, setUser] = useState("");
  const [settings, setSettings] = useState(false);
  const dialog = useRef(null);
  function show(mode) {
    setSettings(mode);
    dialog.current.showModal();
  }
  const close = () => dialog.current.close();
  return (
    <header className="topbar">
      <div className="bar">
        <NavLink to="/" className="wordmark">
          <img src="/shield.svg" alt="" />
          Panic Shield
        </NavLink>
        <nav aria-label="Primary">
          {links.map(([to, title, Icon]) => (
            <NavLink key={to} to={to}>
              <Icon size={17} />
              {title}
            </NavLink>
          ))}
        </nav>
        <div className="tools">
          <button
            className={"settings " + healthStatus.state}
            aria-label="Connection settings"
            title={healthStatus.message}
            onClick={() => show(true)}
          >
            <Settings2 size={20} />
          </button>
          <button className="signin" onClick={() => show(false)}>
            <UserRound size={16} />
            <span>{user || "Sign in"}</span>
          </button>
        </div>
      </div>
      <dialog
        ref={dialog}
        aria-label={settings ? "Connection settings" : "Local profile"}
      >
        <button className="close" aria-label="Close" onClick={close}>
          <X size={20} />
        </button>
        {settings ? (
          <>
            <Settings2 color="#65bdff" />
            <h2>Connection settings</h2>
            <p>
              Live scans send media to this server. Leave blank to use the
              default proxy.
            </p>
            <label>
              API base URL
              <input
                type="url"
                placeholder="Default proxy"
                value={apiBaseUrl}
                onChange={(e) => setApiBaseUrl(e.target.value.trim())}
              />
            </label>
            <button className="btn-secondary" onClick={() => refreshHealth()}>
              <RefreshCw size={15} />
              {healthStatus.message} · Retry
            </button>
            <button className="btn-primary" onClick={close}>
              Done
            </button>
          </>
        ) : (
          <Profile user={user} setUser={setUser} close={close} />
        )}
      </dialog>
    </header>
  );
}
