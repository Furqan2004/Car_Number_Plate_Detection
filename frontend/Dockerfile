# Stage 1: Build the Vite React App
FROM node:18-alpine AS build

WORKDIR /app

# Copy dependency configs
COPY package*.json ./

# Install npm dependencies
RUN npm ci

# Copy the rest of the application
COPY . .

# Build application static assets
RUN npm run build

# Stage 2: Serve the build directory using Nginx
FROM nginx:alpine

# Copy built dist files to Nginx html folder
COPY --from=build /app/dist /usr/share/nginx/html

# Expose HTTP port
EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
