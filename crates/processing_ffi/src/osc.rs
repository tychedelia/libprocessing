use std::ffi::c_char;
use std::net::IpAddr;

use bevy::prelude::Entity;
use processing::prelude::{error::ProcessingError, *};

use crate::{cstr_to_str, error};

fn entity(bits: u64) -> Result<Entity, ProcessingError> {
    Entity::try_from_bits(bits).ok_or(ProcessingError::OscNotFound)
}

#[repr(C)]
pub struct ProcessingOscPeer {
    pub ip: [u8; 4],
    pub port: u16,
}

#[unsafe(no_mangle)]
pub extern "C" fn processing_osc_create(port: u16) -> u64 {
    error::clear_error();
    error::check(|| osc_bind(port))
        .map(Entity::to_bits)
        .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn processing_osc_destroy(endpoint: u64) {
    error::clear_error();
    error::check(|| osc_destroy(entity(endpoint)?));
}

#[unsafe(no_mangle)]
pub extern "C" fn processing_osc_port(endpoint: u64) -> u16 {
    error::clear_error();
    error::check(|| osc_local_port(entity(endpoint)?)).unwrap_or_default()
}

#[unsafe(no_mangle)]
pub extern "C" fn processing_osc_available(endpoint: u64) -> usize {
    error::clear_error();
    error::check(|| osc_available(entity(endpoint)?)).unwrap_or_default()
}

/// Send an OSC message or bundle in wire format.
///
/// # Safety
/// host must be a NUL-terminated UTF-8 string. data must contain len readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn processing_osc_send_packet(
    endpoint: u64,
    host: *const c_char,
    port: u16,
    data: *const u8,
    len: usize,
) {
    error::clear_error();
    error::check(|| {
        if host.is_null() || data.is_null() || len > isize::MAX as usize {
            return Err(ProcessingError::InvalidArgument(
                "invalid OSC host or packet".into(),
            ));
        }
        let host = unsafe { cstr_to_str(host)? };
        let packet = unsafe { std::slice::from_raw_parts(data, len) };
        osc_send_packet(entity(endpoint)?, host, port, packet)
    });
}

/// Returns one OSC message in wire format. Zero means no input.
/// If the result exceeds capacity, retry with that size. The message stays queued.
///
/// # Safety
/// dest must be writable for capacity bytes or null for a size query.
/// peer may be null or a writable ProcessingOscPeer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn processing_osc_read_packet(
    endpoint: u64,
    dest: *mut u8,
    capacity: usize,
    peer: *mut ProcessingOscPeer,
) -> usize {
    error::clear_error();
    error::check(|| {
        if dest.is_null() && capacity != 0 {
            return Err(ProcessingError::InvalidArgument(
                "null OSC destination".into(),
            ));
        }
        match osc_read_packet(entity(endpoint)?, capacity) {
            Ok(None) => Ok(0),
            Err(ProcessingError::OscDestinationTooSmall(required)) => Ok(required),
            Err(e) => Err(e),
            Ok(Some((from, packet))) => {
                let IpAddr::V4(ip) = from.ip() else {
                    unreachable!("OSC binds IPv4 sockets")
                };
                unsafe {
                    std::ptr::copy_nonoverlapping(packet.as_ptr(), dest, packet.len());
                    if !peer.is_null() {
                        peer.write(ProcessingOscPeer {
                            ip: ip.octets(),
                            port: from.port(),
                        });
                    }
                }
                Ok(packet.len())
            }
        }
    })
    .unwrap_or_default()
}
