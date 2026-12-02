use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use crate::{ChatRequest, RemoteClient};

#[no_mangle]
pub extern "C" fn rad_sdk_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

#[no_mangle]
pub unsafe extern "C" fn rad_sdk_remote_create(
    endpoint: *const c_char,
    model: *const c_char,
    api_key: *const c_char,
) -> *mut RemoteClient {
    if endpoint.is_null() || model.is_null() {
        return std::ptr::null_mut();
    }
    let ep = CStr::from_ptr(endpoint).to_string_lossy().into_owned();
    let md = CStr::from_ptr(model).to_string_lossy().into_owned();
    let ak = if api_key.is_null() {
        None
    } else {
        let s = CStr::from_ptr(api_key).to_string_lossy().into_owned();
        if s.is_empty() { None } else { Some(s) }
    };
    Box::into_raw(Box::new(RemoteClient::new(ep, md, ak)))
}

#[no_mangle]
pub unsafe extern "C" fn rad_sdk_remote_chat(
    client: *const RemoteClient,
    prompt: *const c_char,
    max_tokens: usize,
) -> *mut c_char {
    if client.is_null() || prompt.is_null() {
        return std::ptr::null_mut();
    }
    let c = &*client;
    let p = CStr::from_ptr(prompt).to_string_lossy().into_owned();
    let req = ChatRequest::user(p).with_max_tokens(max_tokens);
    match c.chat(&req) {
        Ok(resp) => CString::new(resp.content).map(|s| s.into_raw()).unwrap_or(std::ptr::null_mut()),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_sdk_string_free(s: *mut c_char) {
    if !s.is_null() {
        let _ = CString::from_raw(s);
    }
}

#[no_mangle]
pub unsafe extern "C" fn rad_sdk_remote_free(client: *mut RemoteClient) {
    if !client.is_null() {
        let _ = Box::from_raw(client);
    }
}
