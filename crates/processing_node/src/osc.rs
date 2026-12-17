use napi::bindgen_prelude::{Array, BigInt, Either6, Null, Object, Uint8Array};
use napi::{Env, Error, Result};
use napi_derive::napi;
use processing::prelude::*;

use super::{Entity, ProcessingError, check, id};

fn entity(id: BigInt) -> Result<Entity> {
    let (_, bits, fits) = id.get_u64();
    check(
        Entity::try_from_bits(bits)
            .filter(|_| fits)
            .ok_or(ProcessingError::OscNotFound),
    )
}

#[napi(js_name = "oscCreate")]
pub fn js_osc_create(port: u16) -> Result<BigInt> {
    check(osc_bind(port)).map(id)
}

#[napi(js_name = "oscPort")]
pub fn js_osc_port(endpoint: BigInt) -> Result<u16> {
    check(osc_local_port(entity(endpoint)?))
}

#[napi(js_name = "oscDestroy")]
pub fn js_osc_destroy(endpoint: BigInt) -> Result<()> {
    check(osc_destroy(entity(endpoint)?))
}

#[napi(js_name = "oscAvailable")]
pub fn js_osc_available(endpoint: BigInt) -> Result<u32> {
    check(osc_available(entity(endpoint)?)).map(|count| count as u32)
}

#[napi(js_name = "oscSendPacket")]
pub fn js_osc_send_packet(
    endpoint: BigInt,
    host: String,
    port: u16,
    packet: Uint8Array,
) -> Result<()> {
    check(osc_send_packet(entity(endpoint)?, &host, port, &packet))?;
    Ok(())
}

/// Integral numbers in i32 range use i. Other numbers use f. BigInts use h.
#[napi(js_name = "oscSend")]
pub fn js_osc_send(
    endpoint: BigInt,
    host: String,
    port: u16,
    address: String,
    args: Vec<Either6<f64, String, bool, BigInt, Uint8Array, Null>>,
) -> Result<()> {
    let mut values = Vec::with_capacity(args.len());
    for arg in args {
        values.push(match arg {
            Either6::A(n) if n == n as i32 as f64 => OscType::Int(n as i32),
            Either6::A(n) => OscType::Float(n as f32),
            Either6::B(s) => OscType::String(s),
            Either6::C(b) => OscType::Bool(b),
            Either6::D(n) => {
                let (value, fits) = n.get_i64();
                if !fits {
                    return Err(Error::from_reason("OSC integers must fit in i64"));
                }
                OscType::Long(value)
            }
            Either6::E(bytes) => OscType::Blob(bytes.to_vec()),
            Either6::F(_) => OscType::Nil,
        });
    }
    check(osc_send(entity(endpoint)?, &host, port, &address, values))?;
    Ok(())
}

fn arguments<'env>(env: &'env Env, args: Vec<OscType>) -> Result<Array<'env>> {
    let mut array = Array::from_vec(env, Vec::<u8>::new())?;
    for value in args {
        match value {
            OscType::Int(n) => array.insert(n)?,
            OscType::Long(n) => array.insert(BigInt::from(n))?,
            OscType::Float(n) => array.insert(n as f64)?,
            OscType::Double(n) => array.insert(n)?,
            OscType::String(s) => array.insert(s)?,
            OscType::Char(c) => array.insert(c.to_string())?,
            OscType::Bool(b) => array.insert(b)?,
            OscType::Blob(b) => array.insert(Uint8Array::from(b))?,
            OscType::Nil => array.insert(Null)?,
            OscType::Inf => array.insert(f64::INFINITY)?,
            OscType::Array(a) => array.insert(arguments(env, a.content)?)?,
            OscType::Time(t) => array.insert(vec![t.seconds, t.fractional])?,
            OscType::Color(c) => array.insert(vec![c.red, c.green, c.blue, c.alpha])?,
            OscType::Midi(m) => array.insert(vec![m.port, m.status, m.data1, m.data2])?,
        }
    }
    Ok(array)
}

#[napi(
    js_name = "oscRead",
    ts_return_type = "Array<{address: string, host: string, port: number, args: unknown[]}>"
)]
pub fn js_osc_read(env: &Env, endpoint: BigInt) -> Result<Vec<Object<'_>>> {
    check(osc_read(entity(endpoint)?))?
        .into_iter()
        .map(|received| {
            let mut msg = Object::new(env)?;
            msg.set("host", received.from.ip().to_string())?;
            msg.set("port", received.from.port())?;
            msg.set("address", received.message.addr)?;
            msg.set("args", arguments(env, received.message.args)?)?;
            Ok(msg)
        })
        .collect()
}
