# Channel table (generated from SDK 1.16 headers)

| name | SDK type | streamed unit |
|---|---|---|
| `local.scale` | float | as SDK / dimensionless |
| `game.time` | u32 | s |
| `multiplayer.time.offset` | s32 | s |
| `rest.stop` | s32 | s |
| `mandatory.break` | s32 | s |
| `job.cargo.damage` | float | as SDK / dimensionless |
| `truck.world.placement` | dplacement | m; euler rad |
| `truck.local.velocity.linear` | fvector | m/s |
| `truck.local.velocity.angular` | fvector | rad/s (or rad/s^2) |
| `truck.local.acceleration.linear` | fvector | m/s^2 |
| `truck.local.acceleration.angular` | fvector | rad/s (or rad/s^2) |
| `truck.cabin.offset` | fplacement | m; euler rad |
| `truck.cabin.velocity.angular` | fvector | rad/s (or rad/s^2) |
| `truck.cabin.acceleration.angular` | fvector | rad/s (or rad/s^2) |
| `truck.head.offset` | fplacement | m; euler rad |
| `truck.speed` | float | m/s |
| `truck.engine.rpm` | float | rpm (kept; diagnostic only) |
| `truck.engine.gear` | s32 | as SDK / dimensionless |
| `truck.displayed.gear` | s32 | as SDK / dimensionless |
| `truck.input.steering` | float | as SDK / dimensionless |
| `truck.input.throttle` | float | as SDK / dimensionless |
| `truck.input.brake` | float | as SDK / dimensionless |
| `truck.input.clutch` | float | as SDK / dimensionless |
| `truck.effective.steering` | float | as SDK / dimensionless |
| `truck.effective.throttle` | float | as SDK / dimensionless |
| `truck.effective.brake` | float | as SDK / dimensionless |
| `truck.effective.clutch` | float | as SDK / dimensionless |
| `truck.cruise_control` | float | m/s |
| `truck.hshifter.slot` | u32 | as SDK / dimensionless |
| `truck.hshifter.select` | indexed bool | as SDK / dimensionless |
| `truck.brake.parking` | bool | as SDK / dimensionless |
| `truck.brake.motor` | bool | as SDK / dimensionless |
| `truck.brake.retarder` | u32 | as SDK / dimensionless |
| `truck.brake.air.pressure` | float | Pa |
| `truck.brake.air.pressure.warning` | bool | as SDK / dimensionless |
| `truck.brake.air.pressure.emergency` | bool | as SDK / dimensionless |
| `truck.brake.temperature` | float | K |
| `truck.fuel.amount` | float | m^3 |
| `truck.fuel.warning` | bool | as SDK / dimensionless |
| `truck.fuel.consumption.average` | float | m^3/m |
| `truck.fuel.range` | float | m |
| `truck.adblue` | float | m^3 |
| `truck.adblue.warning` | bool | as SDK / dimensionless |
| `truck.adblue.consumption.average` | float | m^3/m |
| `truck.oil.pressure` | float | Pa |
| `truck.oil.pressure.warning` | bool | as SDK / dimensionless |
| `truck.oil.temperature` | float | K |
| `truck.water.temperature` | float | K |
| `truck.water.temperature.warning` | bool | as SDK / dimensionless |
| `truck.battery.voltage` | float | as SDK / dimensionless |
| `truck.battery.voltage.warning` | bool | as SDK / dimensionless |
| `truck.electric.enabled` | bool | as SDK / dimensionless |
| `truck.engine.enabled` | bool | as SDK / dimensionless |
| `truck.lblinker` | bool | as SDK / dimensionless |
| `truck.rblinker` | bool | as SDK / dimensionless |
| `truck.hazard.warning` | bool | as SDK / dimensionless |
| `truck.light.lblinker` | bool | as SDK / dimensionless |
| `truck.light.rblinker` | bool | as SDK / dimensionless |
| `truck.light.parking` | bool | as SDK / dimensionless |
| `truck.light.beam.low` | bool | as SDK / dimensionless |
| `truck.light.beam.high` | bool | as SDK / dimensionless |
| `truck.light.aux.front` | u32 | as SDK / dimensionless |
| `truck.light.aux.roof` | u32 | as SDK / dimensionless |
| `truck.light.beacon` | bool | as SDK / dimensionless |
| `truck.light.brake` | bool | as SDK / dimensionless |
| `truck.light.reverse` | bool | as SDK / dimensionless |
| `truck.wipers` | bool | as SDK / dimensionless |
| `truck.dashboard.backlight` | float | as SDK / dimensionless |
| `truck.differential_lock` | bool | as SDK / dimensionless |
| `truck.lift_axle` | bool | as SDK / dimensionless |
| `truck.lift_axle.indicator` | bool | as SDK / dimensionless |
| `truck.trailer.lift_axle` | bool | as SDK / dimensionless |
| `truck.trailer.lift_axle.indicator` | bool | as SDK / dimensionless |
| `truck.wear.engine` | float | as SDK / dimensionless |
| `truck.wear.transmission` | float | as SDK / dimensionless |
| `truck.wear.cabin` | float | as SDK / dimensionless |
| `truck.wear.chassis` | float | as SDK / dimensionless |
| `truck.wear.wheels` | float | as SDK / dimensionless |
| `truck.odometer` | float | m |
| `truck.navigation.distance` | float | m |
| `truck.navigation.time` | float | as SDK / dimensionless |
| `truck.navigation.speed.limit` | float | m/s |
| `truck.wheel.suspension.deflection` | indexed float | m |
| `truck.wheel.on_ground` | indexed bool | as SDK / dimensionless |
| `truck.wheel.substance` | indexed u32 | as SDK / dimensionless |
| `truck.wheel.angular_velocity` | indexed float | rad/s |
| `truck.wheel.steering` | indexed float | rad |
| `truck.wheel.rotation` | indexed float | rad |
| `truck.wheel.lift` | indexed float | as SDK / dimensionless |
| `truck.wheel.lift.offset` | indexed float | m |
| `trailer.connected` | bool | as SDK / dimensionless |
| `trailer.cargo.damage` | float | as SDK / dimensionless |
| `trailer.world.placement` | dplacement | m; euler rad |
| `trailer.velocity.linear` | fvector | m/s |
| `trailer.velocity.angular` | fvector | rad/s (or rad/s^2) |
| `trailer.acceleration.linear` | fvector | m/s^2 |
| `trailer.acceleration.angular` | fvector | rad/s (or rad/s^2) |
| `trailer.wear.body` | float | as SDK / dimensionless |
| `trailer.wear.chassis` | float | as SDK / dimensionless |
| `trailer.wear.wheels` | float | as SDK / dimensionless |
| `trailer.wheel.suspension.deflection` | indexed float | m |
| `trailer.wheel.on_ground` | indexed bool | as SDK / dimensionless |
| `trailer.wheel.substance` | indexed u32 | as SDK / dimensionless |
| `trailer.wheel.angular_velocity` | indexed float | rad/s |
| `trailer.wheel.steering` | indexed float | rad |
| `trailer.wheel.rotation` | indexed float | rad |
| `trailer.wheel.lift` | indexed float | as SDK / dimensionless |
| `trailer.wheel.lift.offset` | indexed float | m |
