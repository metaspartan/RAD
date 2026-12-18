use std::collections::BTreeSet;
use std::net::{IpAddr, UdpSocket};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use anyhow::Context;
use axum::Router;
use hyper::server::conn::http1;
use hyper_util::rt::TokioIo;
use hyper_util::service::TowerToHyperService;
use rustls_pki_types::pem::PemObject;
use rustls_pki_types::{CertificateDer, PrivateKeyDer};
use tokio::net::TcpListener;
use tokio_rustls::TlsAcceptor;

fn default_tls_dir() -> PathBuf {
    if let Ok(h) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
        if !h.trim().is_empty() {
            return PathBuf::from(h).join(".rad").join("tls");
        }
    }
    PathBuf::from(".rad_tls")
}

fn collect_lan_sans() -> Vec<String> {
    let mut sans = BTreeSet::new();
    sans.insert("localhost".to_string());
    sans.insert("127.0.0.1".to_string());
    sans.insert("::1".to_string());
    if let Ok(h) = std::env::var("HOSTNAME").or_else(|_| std::env::var("COMPUTERNAME")) {
        let trimmed = h.trim();
        if !trimmed.is_empty() {
            sans.insert(trimmed.to_string());
            if !trimmed.ends_with(".local") {
                sans.insert(format!("{trimmed}.local"));
            }
        }
    }
    for target in ["1.1.1.1:80", "192.168.1.1:80", "10.0.0.1:80"] {
        if let Ok(sock) = UdpSocket::bind("0.0.0.0:0") {
            if sock.connect(target).is_ok() {
                if let Ok(addr) = sock.local_addr() {
                    let ip = addr.ip();
                    if !ip.is_unspecified() && !ip.is_loopback() {
                        sans.insert(ip.to_string());
                    }
                }
            }
        }
    }
    if let Ok(extra) = std::env::var("RAD_UI_TLS_SANS") {
        for part in extra.split(',') {
            let s = part.trim();
            if !s.is_empty() {
                sans.insert(s.to_string());
            }
        }
    }
    sans.into_iter().collect()
}

fn ensure_self_signed_pem(cert_path: &Path, key_path: &Path) -> anyhow::Result<(String, String)> {
    let sans = collect_lan_sans();
    let meta_path = cert_path.with_extension("sans");
    let sans_sig = sans.join(",");
    if cert_path.is_file() && key_path.is_file() {
        let cached_sig = std::fs::read_to_string(&meta_path).unwrap_or_default();
        if cached_sig.trim() == sans_sig {
            if let (Ok(c), Ok(k)) = (std::fs::read_to_string(cert_path), std::fs::read_to_string(key_path)) {
                if !c.is_empty() && !k.is_empty() {
                    return Ok((c, k));
                }
            }
        }
    }
    let mut params = rcgen::CertificateParams::new(Vec::<String>::new())
        .context("create rcgen certificate params")?;
    for entry in &sans {
        if let Ok(ip) = entry.parse::<IpAddr>() {
            params.subject_alt_names.push(rcgen::SanType::IpAddress(ip));
        } else if let Ok(dns) = rcgen::Ia5String::try_from(entry.as_str()) {
            params.subject_alt_names.push(rcgen::SanType::DnsName(dns));
        }
    }
    let mut dn = rcgen::DistinguishedName::new();
    dn.push(rcgen::DnType::CommonName, "RAD Local Console");
    dn.push(rcgen::DnType::OrganizationName, "RAD");
    params.distinguished_name = dn;
    let key_pair = rcgen::KeyPair::generate().context("generate TLS ECDSA keypair")?;
    let cert = params.self_signed(&key_pair).context("self-sign TLS certificate")?;
    let cert_pem = cert.pem();
    let key_pem = key_pair.serialize_pem();
    if let Some(parent) = cert_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(cert_path, &cert_pem);
    let _ = std::fs::write(key_path, &key_pem);
    let _ = std::fs::write(&meta_path, &sans_sig);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(key_path, std::fs::Permissions::from_mode(0o600));
    }
    Ok((cert_pem, key_pem))
}

pub(crate) fn build_tls_acceptor(
    cert_override: Option<&str>,
    key_override: Option<&str>,
) -> anyhow::Result<TlsAcceptor> {
    let _ = rustls::crypto::ring::default_provider().install_default();
    let (cert_pem, key_pem) = match (cert_override, key_override) {
        (Some(c), Some(k)) if !c.trim().is_empty() && !k.trim().is_empty() => (
            std::fs::read_to_string(c).with_context(|| format!("read TLS cert {c}"))?,
            std::fs::read_to_string(k).with_context(|| format!("read TLS key {k}"))?,
        ),
        _ => {
            let dir = default_tls_dir();
            ensure_self_signed_pem(&dir.join("ui_cert.pem"), &dir.join("ui_key.pem"))?
        }
    };
    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_slice_iter(cert_pem.as_bytes())
        .collect::<Result<Vec<_>, _>>()
        .context("parse TLS certificate PEM")?;
    if certs.is_empty() {
        anyhow::bail!("no certificates found in TLS PEM");
    }
    let key = PrivateKeyDer::from_pem_slice(key_pem.as_bytes())
        .context("parse TLS private key PEM")?;
    let mut cfg = rustls::ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .context("build rustls ServerConfig")?;
    cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(TlsAcceptor::from(Arc::new(cfg)))
}

pub(crate) async fn serve_ui_tls(listener: TcpListener, router: Router, acceptor: TlsAcceptor) {
    loop {
        let Ok((stream, _peer)) = listener.accept().await else {
            continue;
        };
        let _ = stream.set_nodelay(true);
        let acc = acceptor.clone();
        let app = router.clone();
        tokio::spawn(async move {
            let Ok(tls_stream) = acc.accept(stream).await else {
                return;
            };
            let io = TokioIo::new(tls_stream);
            let svc = TowerToHyperService::new(app);
            let _ = http1::Builder::new()
                .keep_alive(true)
                .serve_connection(io, svc)
                .with_upgrades()
                .await;
        });
    }
}
