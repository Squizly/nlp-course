FROM maven:3.9-eclipse-temurin-21 AS build
WORKDIR /build
COPY pom.xml .
COPY src ./src
RUN mvn -B -ntp package

FROM eclipse-temurin:21-jre-jammy
WORKDIR /app
COPY --from=build /build/target/linux-hater.jar ./linux-hater.jar
ENTRYPOINT ["sh", "-c", "if [ -t 0 ]; then stty iutf8; fi; exec java -jar /app/linux-hater.jar"]
